use super::*;
use std::cell::RefCell;

const DEPRESSED_MODS: u32 = 1;
const EFFECTIVE_MODS: u32 = 1 << 3;
pub(super) const RIGHT_ALT: u16 = 0xe038;
const LEVEL_THREE_SHIFT: u32 = 0xfe03;
type KeyVisitor = unsafe extern "C" fn(Ptr, u32, Ptr);
type Level = (u32, u32);

#[derive(Clone, Copy)]
struct AltProbe {
    mask: u32,
    level: Level,
    both_orders: bool,
}

#[derive(Clone)]
struct Sample {
    profile: Arc<KeyboardProfile>,
    alt_code: Option<u32>,
    right_alt_levels: [Option<Level>; 2],
    level_mask: u32,
    held_alt_mask: u32,
    shift_codes: [Option<u32>; 2],
    ordinary_alt: [u32; 2],
    shift_actions: [Option<ShiftAction>; 2],
}

#[derive(Clone, Copy)]
struct ShiftAction {
    alone: u32,
    after_alt: u32,
}

pub(super) struct Projection {
    generation: u64,
    cache: RefCell<VecDeque<(u32, Option<Sample>)>>,
    focus_modifiers: RefCell<BTreeMap<u32, [u32; 3]>>,
    #[cfg(test)]
    pub(super) builds: std::cell::Cell<usize>,
    count: LookupMap,
    label: unsafe extern "C" fn(Ptr, u32) -> *const i8,
    keys: unsafe extern "C" fn(Ptr, KeyVisitor, Ptr),
    mod_index: unsafe extern "C" fn(Ptr, *const i8) -> u32,
    new_state: unsafe extern "C" fn(Ptr) -> Ptr,
    update_key: unsafe extern "C" fn(Ptr, u32, i32) -> u32,
    serialize_mods: Lookup,
    key_layout: Lookup,
    key_level: unsafe extern "C" fn(Ptr, u32, u32) -> u32,
}
type LookupMap = unsafe extern "C" fn(Ptr) -> u32;

struct State(Ptr, Release);

impl Drop for State {
    fn drop(&mut self) {
        // SAFETY: this probe owns a state reference. The map and loader outlive the probe.
        unsafe { (self.1)(self.0) };
    }
}

impl Projection {
    pub(super) fn load(lib: Ptr) -> Option<Self> {
        // SAFETY: each function has its xkbcommon C signature. The containing
        // Map keeps the library open for all uses of these entry points.
        unsafe {
            Some(Self {
                generation: KeyboardProfile::generation(),
                cache: RefCell::default(),
                focus_modifiers: RefCell::default(),
                #[cfg(test)]
                builds: std::cell::Cell::default(),
                count: dl_sym(lib, c"xkb_keymap_num_layouts")?,
                label: dl_sym(lib, c"xkb_keymap_layout_get_name")?,
                keys: dl_sym(lib, c"xkb_keymap_key_for_each")?,
                mod_index: dl_sym(lib, c"xkb_keymap_mod_get_index")?,
                new_state: dl_sym(lib, c"xkb_state_new")?,
                update_key: dl_sym(lib, c"xkb_state_update_key")?,
                serialize_mods: dl_sym(lib, c"xkb_state_serialize_mods")?,
                key_layout: dl_sym(lib, c"xkb_state_key_get_layout")?,
                key_level: dl_sym(lib, c"xkb_state_key_get_level")?,
            })
        }
    }

    pub(super) fn profile(&self, map: &Map) -> Option<Arc<KeyboardProfile>> {
        self.sample(map).map(|sample| sample.profile)
    }

    pub(super) fn level_three(&self, map: &Map) -> bool {
        let mask = self.sample(map).map_or(0, |sample| sample.level_mask);
        // SAFETY: read the effective modifiers of the live client state.
        mask != 0 && unsafe { (self.serialize_mods)(map.state, EFFECTIVE_MODS) } & mask == mask
    }

    pub(super) fn right_alt_level_three(&self, map: &Map, code: u32) -> bool {
        let Some(sample) = self.sample(map) else {
            return false;
        };
        // SAFETY: this is a read of the live state before the make, using the
        // physical keycode that was checked by the event-driven probes.
        sample.alt_code == Some(code)
            && unsafe { self.level(map.state, code) }
                .is_some_and(|level| sample.right_alt_levels.contains(&Some(level)))
    }

    pub(super) fn held_actions(
        &self,
        map: &Map,
        codes: impl Iterator<Item = u32> + Clone,
    ) -> HeldActions {
        if codes.clone().next().is_none() {
            return HeldActions::default();
        }
        let Some(sample) = self.sample(map) else {
            return HeldActions::default();
        };
        // SAFETY: this reads the live client state. Latched and locked
        // modifiers can select a level, but do not identify a held key action.
        let depressed = unsafe { (self.serialize_mods)(map.state, DEPRESSED_MODS) };
        let candidates = [
            (sample.alt_code, sample.held_alt_mask),
            (
                sample.shift_codes[0],
                sample.shift_actions[0].map_or(0, |a| a.after_alt),
            ),
            (
                sample.shift_codes[1],
                sample.shift_actions[1].map_or(0, |a| a.after_alt),
            ),
        ];
        let held = |code| codes.clone().any(|key| key == code);
        let supplied_by_others = |code| {
            let mut cached = self.focus_modifiers.borrow_mut();
            codes
                .clone()
                .filter(|&key| key != code)
                .fold(0, |bits, key| {
                    // SAFETY: this is a name lookup on the live keymap.
                    if unsafe { (map.name)(map.keymap, key) }.is_null() {
                        return bits;
                    }
                    let masks = cached.get(&key).copied().unwrap_or_else(|| {
                        let masks = self.probe_focus_modifiers(map, key, sample.shift_codes);
                        if cached.len() < 256 {
                            cached.insert(key, masks);
                        }
                        masks
                    });
                    // A composite action is possible only if every one of
                    // its bits is depressed. Keep alternatives separate
                    // until this test, even when they share a selector.
                    let alternate = candidates
                        .iter()
                        .filter_map(|&(code, mask)| (code == Some(key)).then_some(mask));
                    masks
                        .into_iter()
                        .chain(alternate)
                        .filter(|&mask| depressed & mask == mask)
                        .fold(bits, |bits, mask| bits | mask)
                })
        };
        let mut actions = HeldActions::default();
        if let (Some(alt), mask) = candidates[0] {
            if mask != 0 && depressed & mask == mask && held(alt) {
                let other = supplied_by_others(alt);
                // A retained ordinary Alt action can explain a bit that no
                // other held key supplies. Do not assign another key's
                // selector to right Alt just because both bits are set.
                let ordinary = sample
                    .ordinary_alt
                    .into_iter()
                    .any(|m| depressed & m == m && m & !mask & !other != 0);
                if !ordinary && other & mask != mask {
                    actions.0[0] = Some(alt);
                }
            }
        }
        for (i, action) in sample.shift_actions.into_iter().enumerate() {
            let (Some(code), Some(action)) = (sample.shift_codes[i], action) else {
                continue;
            };
            let mask = action.after_alt;
            if !held(code) || depressed & mask != mask {
                continue;
            }
            // An alternate NoAction depresses no bits at all. The absence
            // of the ordinary Shift modifier still distinguishes it.
            let extra = mask & !action.alone;
            if depressed & action.alone != action.alone
                || (extra != 0 && extra & !supplied_by_others(code) != 0)
            {
                actions.0[i + 1] = Some(code);
            }
        }
        actions
    }

    fn probe_focus_modifiers(&self, map: &Map, code: u32, shifts: [Option<u32>; 2]) -> [u32; 3] {
        // Keep the masks for a fresh press and for a press after either
        // Shift. The other key can retain its action after Shift goes up.
        std::array::from_fn(|i| {
            let shift = match i {
                0 => None,
                _ => match shifts[i - 1] {
                    Some(key) if key != code => Some(key),
                    _ => return 0,
                },
            };
            let Some(server) = self.state(map) else {
                return 0;
            };
            // SAFETY: this probe owns a fresh state on this keymap. Remove
            // the Shift make before reading the other key's contribution.
            unsafe {
                if let Some(shift) = shift {
                    (self.update_key)(server.0, shift, 1);
                }
                (self.update_key)(server.0, code, 1);
                if let Some(shift) = shift {
                    (self.update_key)(server.0, shift, 0);
                }
                (self.serialize_mods)(server.0, DEPRESSED_MODS)
            }
        })
    }

    fn sample(&self, map: &Map) -> Option<Sample> {
        let group = map.group();
        // SAFETY: the live map owns all group data.
        if group >= unsafe { (self.count)(map.keymap) } {
            return None;
        }
        let mut cache = self.cache.borrow_mut();
        if let Some((_, profile)) = cache.back().filter(|(index, _)| *index == group) {
            return profile.clone();
        }
        let entry = if let Some(i) = cache.iter().position(|(idx, _)| *idx == group) {
            cache.remove(i).expect("existing profile entry")
        } else {
            if cache.len() == 4 {
                cache.pop_front();
            }
            #[cfg(test)]
            self.builds.set(self.builds.get() + 1);
            (group, self.project(map, group))
        };
        let result = entry.1.clone();
        cache.push_back(entry);
        result
    }

    fn state(&self, map: &Map) -> Option<State> {
        // SAFETY: map is live and state takes its own reference to the keymap.
        let state = unsafe { (self.new_state)(map.keymap) };
        (!state.is_null()).then(|| State(state, map.release_state))
    }

    fn fixed_vk(scan: u16) -> Option<u16> {
        // VK_RETURN is shared by the two Enter keys. Keep the main position
        // for VK-only queries, while native key events still use their scan.
        if scan == 0xe01c {
            return None;
        }
        virtual_key_for_scan(scan, 0).filter(|&vk| KeyboardProfile::is_fixed_text_vk(vk))
    }

    fn project(&self, map: &Map, group: u32) -> Option<Sample> {
        type Positions<'a> = (&'a Map, BTreeMap<u16, (bool, u32)>);

        unsafe extern "C" fn visit(_: Ptr, code: u32, data: Ptr) {
            // SAFETY: xkbcommon invokes this callback synchronously with a
            // pointer to the unique Positions value passed by project.
            let (map, keys) = unsafe { &mut *data.cast::<Positions<'_>>() };
            let named = map.xcb.then(|| map.position(code)).flatten();
            let Some((scan, _)) = named.or_else(|| code.checked_sub(8).and_then(position)) else {
                return;
            };
            if !KeyboardProfile::is_printable_scan(scan)
                && Projection::fixed_vk(scan).is_none()
                && !matches!(scan, 42 | 54 | RIGHT_ALT)
            {
                return;
            }
            // Prefer a server-provided physical name over evdev inference.
            let priority = (named.is_none(), code);
            keys.entry(scan)
                .and_modify(|previous| *previous = (*previous).min(priority))
                .or_insert(priority);
        }

        let query = self.state(map)?;
        let mut positions: Positions<'_> = (map, BTreeMap::new());
        // SAFETY: both keymap and callback data outlive synchronous iteration.
        unsafe { (self.keys)(map.keymap, visit, ptr::addr_of_mut!(positions).cast()) };
        let code = |scan| positions.1.get(&scan).map(|&(_, code)| code);

        // SAFETY: modifier names and group labels are queried against the live
        // keymap. Only use valid bit indices and borrow labels until map drop.
        let (shift, caps, control, num_lock, hint) = unsafe {
            let bit = |name: &CStr| {
                1u32.checked_shl((self.mod_index)(map.keymap, name.as_ptr()))
                    .unwrap_or(0)
            };
            let label = (self.label)(map.keymap, group);
            let hint = if label.is_null() {
                u16::MAX
            } else {
                match CStr::from_ptr(label).to_bytes() {
                    b"English (US)" => 0x409,
                    b"German" => 0x407,
                    b"French" => 0x40c,
                    _ => u16::MAX,
                }
            };
            // Resolve NumLock through the map's virtual-to-real modifier
            // binding. A conventional core Mod2 binding without the virtual
            // name still works if XKB uses it to drive the Num Lock LED.
            let num = bit(c"NumLock");
            let locked = if num != 0 { num } else { bit(c"Mod2") };
            (map.update)(query.0, 0, 0, locked, 0, 0, group);
            let num_lock = if num != 0 || (map.led)(query.0, c"Num Lock".as_ptr()) > 0 {
                (self.serialize_mods)(query.0, 1 << 2)
            } else {
                0
            };
            (bit(c"Shift"), bit(c"Lock"), bit(c"Control"), num_lock, hint)
        };

        let alt_for = |group, locked, with_shift| {
            let alt = code(RIGHT_ALT)?;
            let target = (group, locked);
            if with_shift {
                if shift == 0 {
                    return None;
                }
                let mut verified = None;
                for key in [42, 54].into_iter().filter_map(code) {
                    if let Some(probe) = self.altgr(map, &query, target, alt, Some((shift, key))) {
                        if probe.both_orders {
                            return Some(probe);
                        }
                        verified = Some(probe);
                    }
                }
                verified
            } else {
                self.altgr(map, &query, target, alt, None)
                    .filter(|probe| probe.mask & (shift | caps | control) == 0)
            }
        };
        let mut rows: Vec<_> = positions
            .1
            .iter()
            .filter(|&(&scan, _)| KeyboardProfile::is_printable_scan(scan))
            .map(|(&scan, &(_, code))| (scan, code, [None; 8]))
            .collect();
        let mut fixed_rows: Vec<_> = positions
            .1
            .iter()
            .filter_map(|(&scan, &(_, code))| Some((Self::fixed_vk(scan)?, code, [None; 16])))
            .collect();
        let verified_selector = |group| {
            let base = alt_for(group, 0, false)?;
            let mask = base.mask;
            let shifted = alt_for(group, 0, true);
            // SAFETY: this is a dedicated client state. The serialized mask
            // came from the corresponding down/up probes on the same map.
            let named = unsafe {
                (map.update)(query.0, mask, 0, 0, 0, 0, group);
                (map.active)(query.0, c"LevelThree".as_ptr(), EFFECTIVE_MODS) > 0
            };
            let changes_level = |base, alt| {
                // SAFETY: both explicit modifier states address this live map.
                unsafe {
                    let levels = |mask| {
                        (map.update)(query.0, mask, 0, 0, 0, 0, group);
                        rows.iter()
                            .map(|&(_, code, _)| self.level(query.0, code))
                            .collect::<Vec<_>>()
                    };
                    levels(base) != levels(alt)
                }
            };
            if !named
                && !changes_level(0, mask)
                && !shifted.is_some_and(|probe| changes_level(shift, probe.mask))
            {
                return None;
            }
            Some((base, shifted))
        };
        let selector = verified_selector(group);
        let altgr = selector.map(|(base, _)| base);
        let shifted = selector.and_then(|(_, shifted)| shifted);
        let level_three = altgr.map_or([None; 4], |base| {
            // Lock can select a different action on RAlt or Shift. If the
            // chosen action cannot be verified under Lock, leave it silent.
            [
                Some(base),
                shifted,
                (caps != 0).then(|| alt_for(group, caps, false)).flatten(),
                (caps != 0).then(|| alt_for(group, caps, true)).flatten(),
            ]
            .map(|probe| probe.filter(|p| p.both_orders).map(|p| p.mask))
        });
        // A held selector keeps its original action across Shift and
        // group changes. Every verified make uses the server probe's
        // group-0 action. Keep fresh lookup eligibility separate below.
        let held_mask = selector
            .or_else(|| {
                if group != 0 {
                    verified_selector(0)
                } else {
                    None
                }
            })
            .map(|(base, _)| base.mask);
        for index in 0..8 {
            let shifted_state = index & 1 != 0;
            let caps_state = index & 2 != 0;
            if shifted_state && shift == 0 || caps_state && caps == 0 {
                continue;
            }
            let locked = if caps_state { caps } else { 0 };
            let depressed = if index < 4 {
                if shifted_state {
                    shift
                } else {
                    0
                }
            } else if let Some(mask) = level_three[index - 4] {
                mask
            } else if let Some(mask) = held_mask {
                mask | if shifted_state { shift } else { 0 }
            } else {
                continue;
            };
            // SAFETY: a dedicated client state with full masks and a valid
            // group. xkbcommon resolves each key's own effective group/level.
            unsafe { (map.update)(query.0, depressed, 0, locked, 0, 0, group) };
            for (_, code, symbols) in &mut rows {
                symbols[index] = map
                    .symbol(query.0, *code)
                    .filter(|(ch, _)| !ch.is_control());
            }
            for (_, code, symbols) in &mut fixed_rows {
                symbols[index] = map.symbol(query.0, *code);
            }
            // SAFETY: sample the same native positions with the actual
            // NumLock binding and the other modifier masks held constant.
            unsafe { (map.update)(query.0, depressed, 0, locked | num_lock, 0, 0, group) };
            for (_, code, symbols) in &mut fixed_rows {
                symbols[index + 8] = map.symbol(query.0, *code);
            }
        }
        let mut profile = KeyboardProfile::project(
            self.generation | u64::from(group),
            hint,
            level_three.map(|mask| mask.is_some()),
            rows.into_iter().map(|(scan, _, symbols)| (scan, symbols)),
            fixed_rows
                .into_iter()
                .map(|(vk, _, symbols)| (vk, symbols))
                .collect(),
        );
        // A Shift key pressed after the selector can activate another
        // modifier. Probe each side on a fresh server state. Only unusual
        // actions need their own character table.
        let mut shift_actions = [None; 2];
        let mut ordinary_alt = [0; 2];
        if let (Some(mask), Some(alt)) = (held_mask, code(RIGHT_ALT)) {
            use keyboard::HeldShift;
            for (slot, scan) in [42, 54].into_iter().enumerate() {
                let Some(key) = code(scan) else { continue };
                let Some(server) = self.state(map) else {
                    continue;
                };
                // Measure Shift alone and the action retained by right Alt
                // if Shift was released outside the window. Keep this probe
                // separate from the opposite order below.
                let Some(first) = self.state(map) else {
                    continue;
                };
                // SAFETY: this isolated server state uses the same keymap.
                let alone = unsafe {
                    (self.update_key)(first.0, key, 1);
                    let alone = (self.serialize_mods)(first.0, DEPRESSED_MODS);
                    (self.update_key)(first.0, alt, 1);
                    (self.update_key)(first.0, key, 0);
                    ordinary_alt[slot] = (self.serialize_mods)(first.0, DEPRESSED_MODS);
                    alone
                };
                // SAFETY: Both states belong to this map. Use the actual
                // action only if the Shift key selects the same group and
                // level on the server probe and in the destination group.
                let (observed, remaining) = unsafe {
                    (self.update_key)(server.0, alt, 1);
                    (map.update)(query.0, mask, 0, 0, 0, 0, group);
                    let Some(level) = self.level(server.0, key) else {
                        continue;
                    };
                    if self.level(query.0, key) != Some(level) {
                        continue;
                    }
                    (self.update_key)(server.0, key, 1);
                    if (map.group)(server.0, 1 << 7) != 0 {
                        continue;
                    }
                    let both = (self.serialize_mods)(server.0, DEPRESSED_MODS);
                    (self.update_key)(server.0, alt, 0);
                    (both, (self.serialize_mods)(server.0, DEPRESSED_MODS))
                };
                if observed == mask | shift && remaining == shift {
                    profile.after_alt[slot] = HeldShift::Normal;
                    continue;
                }
                shift_actions[slot] = Some(ShiftAction {
                    alone,
                    after_alt: remaining,
                });
                let mut extra = Vec::new();
                for (&scan, &(_, key)) in &positions.1 {
                    let Some(vk) = profile.virtual_key(scan).or_else(|| Self::fixed_vk(scan))
                    else {
                        continue;
                    };
                    let symbols = std::array::from_fn(|i| {
                        let locked = [0, caps, num_lock, caps | num_lock][i & 3];
                        let held = if i & 4 == 0 { remaining } else { observed };
                        // An ordinary Shift on the other side can coexist
                        // with this key's retained custom action.
                        let depressed = if i & 8 == 0 { held } else { held | shift };
                        // SAFETY: Only mutate the isolated query state.
                        unsafe { (map.update)(query.0, depressed, 0, locked, 0, 0, group) };
                        map.symbol(query.0, key).filter(|(ch, _)| {
                            !KeyboardProfile::is_printable_scan(scan) || !ch.is_control()
                        })
                    });
                    extra.push((vk, symbols));
                }
                profile.after_alt[slot] = HeldShift::Alternate(extra);
            }
        }
        Some(Sample {
            profile: Arc::new(profile),
            alt_code: code(RIGHT_ALT),
            right_alt_levels: [
                altgr.map(|probe| probe.level),
                altgr.and(shifted).map(|probe| probe.level),
            ],
            level_mask: altgr.map_or(0, |probe| probe.mask),
            held_alt_mask: held_mask.unwrap_or(0),
            shift_codes: [code(42), code(54)],
            ordinary_alt,
            shift_actions,
        })
    }

    unsafe fn level(&self, state: Ptr, key: u32) -> Option<Level> {
        // SAFETY: callers supply a live probe and a key from the same map.
        let layout = unsafe { (self.key_layout)(state, key) };
        if layout == u32::MAX {
            return None;
        }
        // SAFETY: the effective layout just returned is valid for this key.
        let level = unsafe { (self.key_level)(state, key, layout) };
        (level != u32::MAX).then_some((layout, level))
    }

    fn altgr(
        &self,
        map: &Map,
        query: &State,
        (group, locked): (u32, u32),
        alt: u32,
        shift_key: Option<(u32, u32)>,
    ) -> Option<AltProbe> {
        let shift = shift_key.map_or(0, |(mask, _)| mask);
        // The probe state is driven only by key events. A separate client
        // state checks that both modifier keys pick the same layout/level in
        // the target group as in the probe's initial group. A symbol alone
        // cannot prove that a different group has the same key action.
        let server = self.state(map)?;
        // SAFETY: both probes are owned, share the live immutable keymap and
        // keep client mask updates separate from server key updates.
        unsafe {
            let selector = |state, key, depressed, group, locked| {
                (map.update)(state, depressed, 0, locked, 0, 0, group);
                (self.level(state, key), (map.sym)(state, key))
            };
            for mask in [0, shift] {
                let base = selector(query.0, alt, mask, 0, 0);
                if base.0.is_none()
                    || (mask == 0 && base.1 != LEVEL_THREE_SHIFT)
                    || base != selector(query.0, alt, mask, group, locked)
                {
                    return None;
                }
            }
            let press = |key| (self.update_key)(server.0, key, 1);
            let release = |key| (self.update_key)(server.0, key, 0);
            let mask = || (self.serialize_mods)(server.0, DEPRESSED_MODS);
            let effective = || {
                (
                    (self.serialize_mods)(server.0, EFFECTIVE_MODS),
                    (map.group)(server.0, 1 << 7),
                )
            };
            let initial = effective();
            press(alt);
            let alt_mask = mask();
            let unshifted = effective();
            release(alt);
            if alt_mask == 0
                || alt_mask & shift != 0
                || unshifted.1 != initial.1
                || effective() != initial
            {
                return None;
            }

            // First prove the action selected when RAlt follows Shift.
            // A live make can use this proof even if Alt-first would select
            // another action for Shift, making mask 7 unsuitable for queries.
            let expected = alt_mask | shift;
            let mut combined = unshifted;
            if let Some((_, key)) = shift_key {
                let base = selector(query.0, key, 0, 0, 0);
                if base.0.is_none() || base != selector(query.0, key, 0, group, locked) {
                    return None;
                }
                press(key);
                if mask() != shift || effective().1 != initial.1 {
                    return None;
                }
                press(alt);
                combined = effective();
                if mask() != expected || combined.1 != initial.1 {
                    return None;
                }
                release(alt);
                release(key);
                if effective() != initial {
                    return None;
                }
            }

            let level = selector(query.0, alt, shift, group, locked).0?;
            (map.update)(query.0, expected, 0, locked, 0, 0, group);
            let projected = (self.serialize_mods)(query.0, EFFECTIVE_MODS);
            if (projected ^ combined.0) & !locked != 0 || (map.group)(query.0, 1 << 7) != group {
                return None;
            }

            let both_orders = if let Some((_, key)) = shift_key {
                let base = selector(query.0, key, alt_mask, 0, 0);
                if base.0.is_none() || base != selector(query.0, key, alt_mask, group, locked) {
                    false
                } else {
                    press(alt);
                    press(key);
                    let same = mask() == expected && effective() == combined;
                    release(key);
                    release(alt);
                    same && effective() == initial
                }
            } else {
                true
            };
            Some(AltProbe {
                mask: expected,
                level,
                both_orders,
            })
        }
    }
}
