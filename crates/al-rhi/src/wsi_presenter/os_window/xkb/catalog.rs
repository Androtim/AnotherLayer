//! Explicit, host-dependent breadth test. Only use the installed rules here.
use super::*;
use std::collections::BTreeSet;

fn load(layout: &str, variant: &str) -> Result<Map, Failure> {
    let layout = CString::new(layout).unwrap();
    let variant = CString::new(variant).unwrap();
    let mut map = Map::build(|lib, ctx| {
        // Spec: https://xkbcommon.org/doc/current/structxkb__rule__names.html
        // SAFETY: the five ordered pointer fields are live for compilation.
        // Transfer both native references to Map, even on state allocation failure.
        unsafe {
            let compile: unsafe extern "C" fn(Ptr, *const [*const i8; 5], i32) -> Ptr =
                dl_sym(lib, c"xkb_keymap_new_from_names")?;
            let new: unsafe extern "C" fn(Ptr) -> Ptr = dl_sym(lib, c"xkb_state_new")?;
            let names = [c"evdev", c"pc105", &layout, &variant, c""].map(CStr::as_ptr);
            let map = compile(ctx, &names, 0);
            Some((
                map,
                if map.is_null() {
                    ptr::null_mut()
                } else {
                    new(map)
                },
            ))
        }
    })?;
    map.xcb = false;
    Ok(map)
}

// Query a second native instance directly. Do not call Map::symbol, resolve,
// position, profile or the reverse VK table to derive expected characters.
fn compare(map: &Map, reference: &Map, group: u32) -> usize {
    let p = map.profile().expect("missing projection");
    let lib = reference._lib.0;
    let state = reference.state;
    let mut chars = BTreeMap::<char, BTreeSet<u16>>::new();
    let mut vks = BTreeSet::new();
    let mut unreachable = 0;
    let (mut states, mut dead, mut absent, mut other, mut errors) = (0, 0, 0, 0, 0);
    // Spec: https://xkbcommon.org/doc/current/group__state.html
    // SAFETY: reference owns this state, its keymap and all function pointers.
    // Test the actual physical RAlt on a separate server-side state.
    unsafe {
        let new: unsafe extern "C" fn(Ptr) -> Ptr = dl_sym(lib, c"xkb_state_new").unwrap();
        let press: unsafe extern "C" fn(Ptr, u32, i32) -> u32 =
            dl_sym(lib, c"xkb_state_update_key").unwrap();
        let mods: Lookup = dl_sym(lib, c"xkb_state_serialize_mods").unwrap();
        let symbols: unsafe extern "C" fn(Ptr, u32, *mut *const u32) -> i32 =
            dl_sym(lib, c"xkb_state_key_get_syms").unwrap();
        let sequence = |keys: &[u32]| {
            let probe = new(reference.keymap);
            assert!(!probe.is_null());
            let selector = (reference.sym)(probe, 108) == 0xfe03;
            for &key in keys {
                press(probe, key, 1);
            }
            let mask = mods(probe, 1);
            for &key in keys.iter().rev() {
                press(probe, key, 0);
            }
            let clear = mods(probe, 8) == 0;
            (reference.release_state)(probe);
            (selector && clear && mask != 0).then_some(mask)
        };
        let alt = sequence(&[108]);
        let shifted = alt.is_some_and(|mask| {
            [50, 62].into_iter().any(|key| {
                let both = Some(mask | 1);
                sequence(&[key, 108]) == both && sequence(&[108, key]) == both
            })
        });
        errors += usize::from(p.altgr != alt.is_some());
        // evdev pc105 uses physical make+8 and the core Shift and Lock bits.
        for scan in (2..=13)
            .chain(16..=27)
            .chain(30..=41)
            .chain(43..=53)
            .chain([57, 86])
        {
            let code = u32::from(scan) + 8;
            let Some(vk) = p.virtual_key(scan) else {
                absent += 1;
                errors += usize::from(!(reference.name)(reference.keymap, code).is_null());
                continue;
            };
            errors += usize::from(!vks.insert(vk) || p.scan_for_virtual_key(vk) != Some(scan));
            for level in 0..8 {
                let got = p.symbol(vk, level & 1 != 0, level & 2 != 0, level >= 4);
                if level >= 4 && (alt.is_none() || level & 1 != 0 && !shifted) {
                    unreachable += 1;
                    errors += usize::from(got != Some(None));
                    continue;
                }
                let depressed = level & 1 | if level >= 4 { alt.unwrap() } else { 0 };
                (reference.update)(state, depressed, 0, level & 2, 0, 0, group);
                let mut syms = ptr::null();
                let count = symbols(state, code, ptr::addr_of_mut!(syms));
                let expected = if count == 1 {
                    // SAFETY: exactly one borrowed symbol, valid until the next state update.
                    let sym = *syms;
                    let accent = match sym {
                        0xfe50..=0xfe53 => Some(['`', '´', '^', '~'][(sym - 0xfe50) as usize]),
                        0xfe57 => Some('¨'),
                        _ => None,
                    };
                    if let Some(ch) = accent {
                        dead += 1;
                        Some((ch, true))
                    } else {
                        char::from_u32((reference.utf32)(state, code))
                            .filter(|ch| !ch.is_control())
                            .map(|ch| (ch, false))
                    }
                } else {
                    None
                };
                if let Some((ch, false)) = expected {
                    chars.entry(ch).or_default().insert(scan);
                }
                other += usize::from(expected.is_none());
                states += 1;
                if got != Some(expected) {
                    errors += 1;
                    eprintln!("mismatch scan={scan} level={level}");
                }
            }
        }
    }
    let unique = chars.values().filter(|set| set.len() == 1).count();
    eprintln!("group={group} profile=1 positions={} states={states} unique={unique} ambiguous={} unreachable={unreachable} absent={absent} dead={dead} silent_or_unsupported={other} altgr={} errors={errors}",
        vks.len(), chars.len() - unique, p.altgr);
    errors + usize::from(states == 0)
}

#[test]
#[ignore = "requires libxkbcommon and the installed XKB catalog"]
fn keyboard_xkb_catalog() {
    let rules = std::fs::read_to_string("/usr/share/X11/xkb/rules/evdev.lst").unwrap();
    let mut section = "";
    let mut pairs = BTreeSet::new();
    for line in rules.lines() {
        let mut words = line.split_whitespace();
        let Some(name) = words.next() else { continue };
        match (name, section) {
            ("!", _) => section = words.next().unwrap(),
            (_, "layout") => {
                pairs.insert((name, ""));
            }
            (_, "variant") => {
                pairs.insert((words.next().unwrap().strip_suffix(':').unwrap(), name));
            }
            _ => {}
        }
    }
    let basic = pairs
        .iter()
        .filter(|(_, variant)| variant.is_empty())
        .count();
    assert!(basic > 0 && pairs.len() > basic);
    let (mut compiled, mut groups, mut errors) = (0, 0, 0);
    for &(layout, variant) in &pairs {
        let mut map = match load(layout, variant) {
            Ok(map) => map,
            Err(Failure::Invalid) => {
                eprintln!("catalog {layout}({variant}) invalid keymap or state");
                continue;
            }
            Err(reason) => panic!("XKB unavailable: {reason:?}"),
        };
        compiled += 1;
        let reference = load(layout, variant).unwrap();
        // SAFETY: the map owns both the function and the XKB keymap.
        let count = unsafe {
            let layouts: unsafe extern "C" fn(Ptr) -> u32 =
                dl_sym(map._lib.0, c"xkb_keymap_num_layouts").unwrap();
            layouts(map.keymap)
        };
        assert_ne!(count, 0);
        for group in 0..count {
            map.masks([0, 0, 0, group]);
            assert_eq!(map.group(), group);
            eprint!("catalog {layout}({variant}) ");
            errors += compare(&map, &reference, group);
            groups += 1;
        }
    }
    eprintln!(
        "base={basic} variants={} compiled={compiled}/{} groups={groups} errors={errors}",
        pairs.len() - basic,
        pairs.len()
    );
    assert!(compiled > 0 && groups >= compiled);
    assert_eq!(errors, 0);
}
