//! Pure-Rust X11/XCB pointer event structs and translation into Win32 mouse messages.
//!
//! Feeds the shared `MouseState` queue used by the Wayland pointer listener in
//! `wsi_presenter`, with zero external crates and zero link-time `libxcb` dependency.

// Spec: https://xcb.freedesktop.org/manual/xproto_8h_source.html
// Spec: https://learn.microsoft.com/en-us/windows/win32/inputdev/about-mouse-input

use crate::wsi_presenter::{MouseState, MK_CONTROL, MK_LBUTTON, MK_MBUTTON, MK_RBUTTON, MK_SHIFT};

/// Core X11 `ButtonPress` event opcode (`xcb_button_press_event_t`).
pub const XCB_BUTTON_PRESS: u8 = 4;
/// Core X11 `ButtonRelease` event opcode (`xcb_button_release_event_t`).
pub const XCB_BUTTON_RELEASE: u8 = 5;
/// Core X11 `MotionNotify` event opcode (`xcb_motion_notify_event_t`).
pub const XCB_MOTION_NOTIFY: u8 = 6;
/// Core X11 `EnterNotify` event opcode (`xcb_enter_notify_event_t`).
pub const XCB_ENTER_NOTIFY: u8 = 7;
/// Core X11 `LeaveNotify` event opcode (`xcb_leave_notify_event_t`).
pub const XCB_LEAVE_NOTIFY: u8 = 8;

/// Bitmask stripping the X11 `SendEvent` flag (`0x80`) from `response_type`.
pub const XCB_RESPONSE_TYPE_MASK: u8 = 0x7F;
/// High bit set on `response_type` for synthetic events generated via `SendEvent`.
pub const XCB_SEND_EVENT_BIT: u8 = 0x80;

/// XCB window event mask bit requesting `ButtonPress` events (`1 << 2`).
pub const XCB_EVENT_MASK_BUTTON_PRESS: u32 = 1 << 2;
/// XCB window event mask bit requesting `ButtonRelease` events (`1 << 3`).
pub const XCB_EVENT_MASK_BUTTON_RELEASE: u32 = 1 << 3;
/// XCB window event mask bit requesting `EnterNotify` events (`1 << 4`).
pub const XCB_EVENT_MASK_ENTER_WINDOW: u32 = 1 << 4;
/// XCB window event mask bit requesting `LeaveNotify` events (`1 << 5`).
pub const XCB_EVENT_MASK_LEAVE_WINDOW: u32 = 1 << 5;
/// XCB window event mask bit requesting `MotionNotify` events (`1 << 6`).
pub const XCB_EVENT_MASK_POINTER_MOTION: u32 = 1 << 6;

/// Combined XCB event mask bits needed for pointer motion, buttons, wheel, and crossing.
pub const XCB_POINTER_EVENT_MASK: u32 = XCB_EVENT_MASK_BUTTON_PRESS
    | XCB_EVENT_MASK_BUTTON_RELEASE
    | XCB_EVENT_MASK_ENTER_WINDOW
    | XCB_EVENT_MASK_LEAVE_WINDOW
    | XCB_EVENT_MASK_POINTER_MOTION;

/// X11 pointer button 1 (Left mouse button).
pub const XCB_BUTTON_INDEX_1: u8 = 1;
/// X11 pointer button 2 (Middle mouse button).
pub const XCB_BUTTON_INDEX_2: u8 = 2;
/// X11 pointer button 3 (Right mouse button).
pub const XCB_BUTTON_INDEX_3: u8 = 3;
/// X11 pointer button 4 (Scroll wheel up, `+120` Win32 delta).
pub const XCB_BUTTON_INDEX_4: u8 = 4;
/// X11 pointer button 5 (Scroll wheel down, `-120` Win32 delta).
pub const XCB_BUTTON_INDEX_5: u8 = 5;
/// X11 pointer button 6 (Horizontal scroll wheel left, `-120` Win32 `WM_MOUSEHWHEEL` delta).
pub const XCB_BUTTON_INDEX_6: u8 = 6;
/// X11 pointer button 7 (Horizontal scroll wheel right, `+120` Win32 `WM_MOUSEHWHEEL` delta).
pub const XCB_BUTTON_INDEX_7: u8 = 7;

/// Standard Win32 `WHEEL_DELTA` increment per discrete scroll notch (`120`).
pub const XCB_WHEEL_DELTA: i32 = 120;

/// X11 `KeyButMask` bit for Shift modifier (`1 << 0`).
pub const XCB_MOD_MASK_SHIFT: u16 = 1 << 0;
/// X11 `KeyButMask` bit for Control modifier (`1 << 2`).
pub const XCB_MOD_MASK_CONTROL: u16 = 1 << 2;
/// X11 `KeyButMask` bit for button 1 held prior to event (`1 << 8`).
pub const XCB_BUTTON_MASK_1: u16 = 1 << 8;
/// X11 `KeyButMask` bit for button 2 (middle) held prior to event (`1 << 9`).
pub const XCB_BUTTON_MASK_2: u16 = 1 << 9;
/// X11 `KeyButMask` bit for button 3 (right) held prior to event (`1 << 10`).
pub const XCB_BUTTON_MASK_3: u16 = 1 << 10;

const EVDEV_BTN_LEFT: u32 = 0x110;
const EVDEV_BTN_RIGHT: u32 = 0x111;
const EVDEV_BTN_MIDDLE: u32 = 0x112;

/// Native 32-byte layout for `xcb_button_press_event_t` (and `xcb_button_release_event_t`).
#[allow(non_camel_case_types)]
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct xcb_button_press_event_t {
    pub response_type: u8,
    pub detail: u8,
    pub sequence: u16,
    pub time: u32,
    pub root: u32,
    pub event: u32,
    pub child: u32,
    pub root_x: i16,
    pub root_y: i16,
    pub event_x: i16,
    pub event_y: i16,
    pub state: u16,
    pub same_screen: u8,
    pub pad0: u8,
}

/// Alias matching `<xcb/xproto.h>` where release shares the press struct layout.
#[allow(non_camel_case_types)]
pub type xcb_button_release_event_t = xcb_button_press_event_t;

/// Native 32-byte layout for `xcb_motion_notify_event_t`.
#[allow(non_camel_case_types)]
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct xcb_motion_notify_event_t {
    pub response_type: u8,
    pub detail: u8,
    pub sequence: u16,
    pub time: u32,
    pub root: u32,
    pub event: u32,
    pub child: u32,
    pub root_x: i16,
    pub root_y: i16,
    pub event_x: i16,
    pub event_y: i16,
    pub state: u16,
    pub same_screen: u8,
    pub pad0: u8,
}

/// Native 32-byte layout for `xcb_enter_notify_event_t` (and `xcb_leave_notify_event_t`).
#[allow(non_camel_case_types)]
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct xcb_enter_notify_event_t {
    pub response_type: u8,
    pub detail: u8,
    pub sequence: u16,
    pub time: u32,
    pub root: u32,
    pub event: u32,
    pub child: u32,
    pub root_x: i16,
    pub root_y: i16,
    pub event_x: i16,
    pub event_y: i16,
    pub state: u16,
    pub mode: u8,
    pub same_screen_focus: u8,
}

/// Alias matching `<xcb/xproto.h>` where leave shares the enter struct layout.
#[allow(non_camel_case_types)]
pub type xcb_leave_notify_event_t = xcb_enter_notify_event_t;

const _: () = assert!(std::mem::size_of::<xcb_button_press_event_t>() == 32);
const _: () = assert!(std::mem::size_of::<xcb_motion_notify_event_t>() == 32);
const _: () = assert!(std::mem::size_of::<xcb_enter_notify_event_t>() == 32);

/// Decoded XCB pointer event variants mapped from core X11 wire packets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum XcbPointerEvent {
    ButtonPress(xcb_button_press_event_t),
    ButtonRelease(xcb_button_release_event_t),
    MotionNotify(xcb_motion_notify_event_t),
    EnterNotify(xcb_enter_notify_event_t),
    LeaveNotify(xcb_leave_notify_event_t),
}

#[derive(Clone, Copy)]
struct CommonWireFields {
    response_type: u8,
    detail: u8,
    sequence: u16,
    time: u32,
    root: u32,
    event: u32,
    child: u32,
    root_x: i16,
    root_y: i16,
    event_x: i16,
    event_y: i16,
    state: u16,
    tail0: u8,
    tail1: u8,
}

impl CommonWireFields {
    fn from_bytes(raw: &[u8; 32]) -> Self {
        Self {
            response_type: raw[0],
            detail: raw[1],
            sequence: u16::from_ne_bytes([raw[2], raw[3]]),
            time: u32::from_ne_bytes([raw[4], raw[5], raw[6], raw[7]]),
            root: u32::from_ne_bytes([raw[8], raw[9], raw[10], raw[11]]),
            event: u32::from_ne_bytes([raw[12], raw[13], raw[14], raw[15]]),
            child: u32::from_ne_bytes([raw[16], raw[17], raw[18], raw[19]]),
            root_x: i16::from_ne_bytes([raw[20], raw[21]]),
            root_y: i16::from_ne_bytes([raw[22], raw[23]]),
            event_x: i16::from_ne_bytes([raw[24], raw[25]]),
            event_y: i16::from_ne_bytes([raw[26], raw[27]]),
            state: u16::from_ne_bytes([raw[28], raw[29]]),
            tail0: raw[30],
            tail1: raw[31],
        }
    }

    fn to_bytes(self) -> [u8; 32] {
        let mut out = [0u8; 32];
        out[0] = self.response_type;
        out[1] = self.detail;
        out[2..4].copy_from_slice(&self.sequence.to_ne_bytes());
        out[4..8].copy_from_slice(&self.time.to_ne_bytes());
        out[8..12].copy_from_slice(&self.root.to_ne_bytes());
        out[12..16].copy_from_slice(&self.event.to_ne_bytes());
        out[16..20].copy_from_slice(&self.child.to_ne_bytes());
        out[20..22].copy_from_slice(&self.root_x.to_ne_bytes());
        out[22..24].copy_from_slice(&self.root_y.to_ne_bytes());
        out[24..26].copy_from_slice(&self.event_x.to_ne_bytes());
        out[26..28].copy_from_slice(&self.event_y.to_ne_bytes());
        out[28..30].copy_from_slice(&self.state.to_ne_bytes());
        out[30] = self.tail0;
        out[31] = self.tail1;
        out
    }
}

impl xcb_button_press_event_t {
    /// Decodes a 32-byte native-endian XCB wire packet into `xcb_button_press_event_t`.
    #[must_use]
    pub fn from_bytes(raw: &[u8; 32]) -> Self {
        let f = CommonWireFields::from_bytes(raw);
        Self {
            response_type: f.response_type,
            detail: f.detail,
            sequence: f.sequence,
            time: f.time,
            root: f.root,
            event: f.event,
            child: f.child,
            root_x: f.root_x,
            root_y: f.root_y,
            event_x: f.event_x,
            event_y: f.event_y,
            state: f.state,
            same_screen: f.tail0,
            pad0: f.tail1,
        }
    }

    /// Encodes `xcb_button_press_event_t` into a 32-byte native-endian XCB wire packet.
    #[must_use]
    pub fn to_bytes(&self) -> [u8; 32] {
        CommonWireFields {
            response_type: self.response_type,
            detail: self.detail,
            sequence: self.sequence,
            time: self.time,
            root: self.root,
            event: self.event,
            child: self.child,
            root_x: self.root_x,
            root_y: self.root_y,
            event_x: self.event_x,
            event_y: self.event_y,
            state: self.state,
            tail0: self.same_screen,
            tail1: self.pad0,
        }
        .to_bytes()
    }
}

impl xcb_motion_notify_event_t {
    /// Decodes a 32-byte native-endian XCB wire packet into `xcb_motion_notify_event_t`.
    #[must_use]
    pub fn from_bytes(raw: &[u8; 32]) -> Self {
        let f = CommonWireFields::from_bytes(raw);
        Self {
            response_type: f.response_type,
            detail: f.detail,
            sequence: f.sequence,
            time: f.time,
            root: f.root,
            event: f.event,
            child: f.child,
            root_x: f.root_x,
            root_y: f.root_y,
            event_x: f.event_x,
            event_y: f.event_y,
            state: f.state,
            same_screen: f.tail0,
            pad0: f.tail1,
        }
    }

    /// Encodes `xcb_motion_notify_event_t` into a 32-byte native-endian XCB wire packet.
    #[must_use]
    pub fn to_bytes(&self) -> [u8; 32] {
        CommonWireFields {
            response_type: self.response_type,
            detail: self.detail,
            sequence: self.sequence,
            time: self.time,
            root: self.root,
            event: self.event,
            child: self.child,
            root_x: self.root_x,
            root_y: self.root_y,
            event_x: self.event_x,
            event_y: self.event_y,
            state: self.state,
            tail0: self.same_screen,
            tail1: self.pad0,
        }
        .to_bytes()
    }
}

impl xcb_enter_notify_event_t {
    /// Decodes a 32-byte native-endian XCB wire packet into `xcb_enter_notify_event_t`.
    #[must_use]
    pub fn from_bytes(raw: &[u8; 32]) -> Self {
        let f = CommonWireFields::from_bytes(raw);
        Self {
            response_type: f.response_type,
            detail: f.detail,
            sequence: f.sequence,
            time: f.time,
            root: f.root,
            event: f.event,
            child: f.child,
            root_x: f.root_x,
            root_y: f.root_y,
            event_x: f.event_x,
            event_y: f.event_y,
            state: f.state,
            mode: f.tail0,
            same_screen_focus: f.tail1,
        }
    }

    /// Encodes `xcb_enter_notify_event_t` into a 32-byte native-endian XCB wire packet.
    #[must_use]
    pub fn to_bytes(&self) -> [u8; 32] {
        CommonWireFields {
            response_type: self.response_type,
            detail: self.detail,
            sequence: self.sequence,
            time: self.time,
            root: self.root,
            event: self.event,
            child: self.child,
            root_x: self.root_x,
            root_y: self.root_y,
            event_x: self.event_x,
            event_y: self.event_y,
            state: self.state,
            tail0: self.mode,
            tail1: self.same_screen_focus,
        }
        .to_bytes()
    }
}

/// Decodes a raw 32-byte XCB event packet if its masked `response_type` (`& 0x7F`) is a pointer event.
#[must_use]
pub fn decode_xcb_pointer_event(raw: &[u8; 32]) -> Option<XcbPointerEvent> {
    match raw[0] & XCB_RESPONSE_TYPE_MASK {
        XCB_BUTTON_PRESS => Some(XcbPointerEvent::ButtonPress(
            xcb_button_press_event_t::from_bytes(raw),
        )),
        XCB_BUTTON_RELEASE => Some(XcbPointerEvent::ButtonRelease(
            xcb_button_release_event_t::from_bytes(raw),
        )),
        XCB_MOTION_NOTIFY => Some(XcbPointerEvent::MotionNotify(
            xcb_motion_notify_event_t::from_bytes(raw),
        )),
        XCB_ENTER_NOTIFY => Some(XcbPointerEvent::EnterNotify(
            xcb_enter_notify_event_t::from_bytes(raw),
        )),
        XCB_LEAVE_NOTIFY => Some(XcbPointerEvent::LeaveNotify(
            xcb_leave_notify_event_t::from_bytes(raw),
        )),
        _ => None,
    }
}

const fn state_modifiers_to_win32(state: u16) -> u32 {
    let mut flags = 0u32;
    if state & XCB_MOD_MASK_SHIFT != 0 {
        flags |= MK_SHIFT;
    }
    if state & XCB_MOD_MASK_CONTROL != 0 {
        flags |= MK_CONTROL;
    }
    flags
}

const fn state_buttons_to_win32(state: u16) -> u32 {
    let mut flags = 0u32;
    if state & XCB_BUTTON_MASK_1 != 0 {
        flags |= MK_LBUTTON;
    }
    if state & XCB_BUTTON_MASK_2 != 0 {
        flags |= MK_MBUTTON;
    }
    if state & XCB_BUTTON_MASK_3 != 0 {
        flags |= MK_RBUTTON;
    }
    flags
}

fn translate_fields(
    response_type: u8,
    detail: u8,
    event_x: i16,
    event_y: i16,
    state: u16,
    mouse: &mut MouseState,
) -> bool {
    let kind = response_type & XCB_RESPONSE_TYPE_MASK;
    let x = i32::from(event_x);
    let y = i32::from(event_y);
    let mod_flags = state_modifiers_to_win32(state);

    match kind {
        XCB_BUTTON_PRESS | XCB_BUTTON_RELEASE => {
            let down = kind == XCB_BUTTON_PRESS;
            match detail {
                XCB_BUTTON_INDEX_1 | XCB_BUTTON_INDEX_2 | XCB_BUTTON_INDEX_3 => {
                    let evdev_btn = match detail {
                        XCB_BUTTON_INDEX_1 => EVDEV_BTN_LEFT,
                        XCB_BUTTON_INDEX_2 => EVDEV_BTN_MIDDLE,
                        _ => EVDEV_BTN_RIGHT,
                    };
                    mouse.set_position_px(x, y);
                    mouse.button_with_modifiers(evdev_btn, down, mod_flags);
                }
                // X11 sends both ButtonPress and ButtonRelease per scroll notch; act on press only.
                XCB_BUTTON_INDEX_4 | XCB_BUTTON_INDEX_5 if down => {
                    let delta = if detail == XCB_BUTTON_INDEX_4 {
                        XCB_WHEEL_DELTA
                    } else {
                        -XCB_WHEEL_DELTA
                    };
                    mouse.set_position_px(x, y);
                    mouse.wheel_with_wparam_flags(delta, mod_flags);
                }
                XCB_BUTTON_INDEX_6 | XCB_BUTTON_INDEX_7 if down => {
                    let delta = if detail == XCB_BUTTON_INDEX_7 {
                        XCB_WHEEL_DELTA
                    } else {
                        -XCB_WHEEL_DELTA
                    };
                    mouse.set_position_px(x, y);
                    mouse.hwheel_with_wparam_flags(delta, mod_flags);
                }
                _ => {}
            }
            true
        }
        XCB_MOTION_NOTIFY => {
            let extra = state_buttons_to_win32(state) | mod_flags;
            mouse.motion_px_with_state(x, y, extra);
            true
        }
        XCB_ENTER_NOTIFY => {
            mouse.sync_buttons(state_buttons_to_win32(state));
            mouse.motion_px_with_state(x, y, mod_flags);
            true
        }
        XCB_LEAVE_NOTIFY => true,
        _ => false,
    }
}

/// Translates a raw 32-byte XCB event packet into Win32 mouse messages on `mouse`.
///
/// Strips the `0x80` `SendEvent` bit using `& 0x7F` and returns `true` for XCB pointer
/// opcodes (`4..=8`), or `false` for non-pointer events.
pub fn translate_xcb_pointer_event(raw: &[u8; 32], mouse: &mut MouseState) -> bool {
    let f = CommonWireFields::from_bytes(raw);
    translate_fields(
        f.response_type,
        f.detail,
        f.event_x,
        f.event_y,
        f.state,
        mouse,
    )
}

/// Translates a decoded `XcbPointerEvent` into Win32 mouse messages on `mouse`.
pub fn translate_xcb_typed_pointer_event(ev: XcbPointerEvent, mouse: &mut MouseState) -> bool {
    match ev {
        XcbPointerEvent::ButtonPress(b) | XcbPointerEvent::ButtonRelease(b) => {
            translate_xcb_button_event(&b, mouse)
        }
        XcbPointerEvent::MotionNotify(m) => translate_xcb_motion_event(&m, mouse),
        XcbPointerEvent::EnterNotify(e) | XcbPointerEvent::LeaveNotify(e) => {
            translate_xcb_crossing_event(&e, mouse)
        }
    }
}

/// Translates an `xcb_button_press_event_t` (press or release) into Win32 mouse messages on `mouse`.
pub fn translate_xcb_button_event(ev: &xcb_button_press_event_t, mouse: &mut MouseState) -> bool {
    let kind = ev.response_type & XCB_RESPONSE_TYPE_MASK;
    if kind != XCB_BUTTON_PRESS && kind != XCB_BUTTON_RELEASE {
        return false;
    }
    translate_fields(
        ev.response_type,
        ev.detail,
        ev.event_x,
        ev.event_y,
        ev.state,
        mouse,
    )
}

/// Translates an `xcb_motion_notify_event_t` into Win32 `WM_MOUSEMOVE` on `mouse`.
pub fn translate_xcb_motion_event(ev: &xcb_motion_notify_event_t, mouse: &mut MouseState) -> bool {
    if (ev.response_type & XCB_RESPONSE_TYPE_MASK) != XCB_MOTION_NOTIFY {
        return false;
    }
    translate_fields(
        ev.response_type,
        ev.detail,
        ev.event_x,
        ev.event_y,
        ev.state,
        mouse,
    )
}

/// Translates an `xcb_enter_notify_event_t` / `xcb_leave_notify_event_t` onto `mouse`.
pub fn translate_xcb_crossing_event(ev: &xcb_enter_notify_event_t, mouse: &mut MouseState) -> bool {
    let kind = ev.response_type & XCB_RESPONSE_TYPE_MASK;
    if kind != XCB_ENTER_NOTIFY && kind != XCB_LEAVE_NOTIFY {
        return false;
    }
    translate_fields(
        ev.response_type,
        ev.detail,
        ev.event_x,
        ev.event_y,
        ev.state,
        mouse,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    const WM_MOUSEMOVE: u32 = 0x0200;
    const WM_LBUTTONDOWN: u32 = 0x0201;
    const WM_LBUTTONUP: u32 = 0x0202;
    const WM_RBUTTONDOWN: u32 = 0x0204;
    const WM_RBUTTONUP: u32 = 0x0205;
    const WM_MBUTTONDOWN: u32 = 0x0207;
    const WM_MBUTTONUP: u32 = 0x0208;
    const WM_MOUSEWHEEL: u32 = 0x020A;
    const WM_MOUSEHWHEEL: u32 = 0x020E;

    fn wheel_wparam(delta: i16, low_flags: u32) -> u32 {
        (u32::from(delta as u16) << 16) | low_flags
    }

    #[test]
    fn xcb_pointer_structs_match_32_byte_wire_layout() {
        assert_eq!(size_of::<xcb_button_press_event_t>(), 32);
        assert_eq!(size_of::<xcb_motion_notify_event_t>(), 32);
        assert_eq!(size_of::<xcb_enter_notify_event_t>(), 32);

        assert_eq!(offset_of!(xcb_button_press_event_t, response_type), 0);
        assert_eq!(offset_of!(xcb_button_press_event_t, detail), 1);
        assert_eq!(offset_of!(xcb_button_press_event_t, sequence), 2);
        assert_eq!(offset_of!(xcb_button_press_event_t, time), 4);
        assert_eq!(offset_of!(xcb_button_press_event_t, root), 8);
        assert_eq!(offset_of!(xcb_button_press_event_t, event), 12);
        assert_eq!(offset_of!(xcb_button_press_event_t, child), 16);
        assert_eq!(offset_of!(xcb_button_press_event_t, root_x), 20);
        assert_eq!(offset_of!(xcb_button_press_event_t, root_y), 22);
        assert_eq!(offset_of!(xcb_button_press_event_t, event_x), 24);
        assert_eq!(offset_of!(xcb_button_press_event_t, event_y), 26);
        assert_eq!(offset_of!(xcb_button_press_event_t, state), 28);
        assert_eq!(offset_of!(xcb_button_press_event_t, same_screen), 30);
        assert_eq!(offset_of!(xcb_button_press_event_t, pad0), 31);

        assert_eq!(offset_of!(xcb_motion_notify_event_t, event_x), 24);
        assert_eq!(offset_of!(xcb_motion_notify_event_t, event_y), 26);
        assert_eq!(offset_of!(xcb_motion_notify_event_t, state), 28);

        assert_eq!(offset_of!(xcb_enter_notify_event_t, event_x), 24);
        assert_eq!(offset_of!(xcb_enter_notify_event_t, event_y), 26);
        assert_eq!(offset_of!(xcb_enter_notify_event_t, state), 28);
        assert_eq!(offset_of!(xcb_enter_notify_event_t, mode), 30);
        assert_eq!(offset_of!(xcb_enter_notify_event_t, same_screen_focus), 31);

        let sample = xcb_button_press_event_t {
            response_type: XCB_BUTTON_PRESS,
            detail: XCB_BUTTON_INDEX_3,
            sequence: 0x1234,
            time: 0x5678_9ABC,
            root: 1,
            event: 2,
            child: 3,
            root_x: 640,
            root_y: 480,
            event_x: -17,
            event_y: 255,
            state: XCB_BUTTON_MASK_1 | XCB_MOD_MASK_SHIFT,
            same_screen: 1,
            pad0: 0,
        };
        let bytes = sample.to_bytes();
        assert_eq!(xcb_button_press_event_t::from_bytes(&bytes), sample);
    }

    #[test]
    fn pointer_motion_emits_wm_mousemove_and_updates_position() {
        let mut mouse = MouseState::default();
        let ev = xcb_motion_notify_event_t {
            response_type: XCB_MOTION_NOTIFY,
            event_x: 320,
            event_y: 180,
            ..Default::default()
        };
        assert!(translate_xcb_pointer_event(&ev.to_bytes(), &mut mouse));
        assert_eq!(mouse.position(), (320, 180));
        assert_eq!(mouse.take_pending(), vec![(WM_MOUSEMOVE, 0, 320, 180)]);
    }

    #[test]
    fn left_middle_right_button_press_and_release_mapping() {
        let mut mouse = MouseState::default();
        let events = [
            // Left press at (10, 20)
            xcb_button_press_event_t {
                response_type: XCB_BUTTON_PRESS,
                detail: XCB_BUTTON_INDEX_1,
                event_x: 10,
                event_y: 20,
                state: 0,
                ..Default::default()
            },
            // Middle press while Left is held -> MK_LBUTTON | MK_MBUTTON (0x11)
            xcb_button_press_event_t {
                response_type: XCB_BUTTON_PRESS,
                detail: XCB_BUTTON_INDEX_2,
                event_x: 15,
                event_y: 25,
                state: XCB_BUTTON_MASK_1,
                ..Default::default()
            },
            // Right press while Left + Middle held -> 0x13
            xcb_button_press_event_t {
                response_type: XCB_BUTTON_PRESS,
                detail: XCB_BUTTON_INDEX_3,
                event_x: 20,
                event_y: 30,
                state: XCB_BUTTON_MASK_1 | XCB_BUTTON_MASK_2,
                ..Default::default()
            },
            // Release Middle -> 0x3 (Left + Right remain)
            xcb_button_press_event_t {
                response_type: XCB_BUTTON_RELEASE,
                detail: XCB_BUTTON_INDEX_2,
                event_x: 22,
                event_y: 32,
                state: XCB_BUTTON_MASK_1 | XCB_BUTTON_MASK_2 | XCB_BUTTON_MASK_3,
                ..Default::default()
            },
            // Release Right -> 0x1 (Left remains)
            xcb_button_press_event_t {
                response_type: XCB_BUTTON_RELEASE,
                detail: XCB_BUTTON_INDEX_3,
                event_x: 24,
                event_y: 34,
                state: XCB_BUTTON_MASK_1 | XCB_BUTTON_MASK_3,
                ..Default::default()
            },
            // Release Left -> 0x0
            xcb_button_press_event_t {
                response_type: XCB_BUTTON_RELEASE,
                detail: XCB_BUTTON_INDEX_1,
                event_x: 26,
                event_y: 36,
                state: XCB_BUTTON_MASK_1,
                ..Default::default()
            },
        ];

        for ev in &events {
            assert!(translate_xcb_pointer_event(&ev.to_bytes(), &mut mouse));
        }

        assert_eq!(
            mouse.take_pending(),
            vec![
                (WM_LBUTTONDOWN, MK_LBUTTON, 10, 20),
                (WM_MBUTTONDOWN, MK_LBUTTON | MK_MBUTTON, 15, 25),
                (WM_RBUTTONDOWN, MK_LBUTTON | MK_MBUTTON | MK_RBUTTON, 20, 30),
                (WM_MBUTTONUP, MK_LBUTTON | MK_RBUTTON, 22, 32),
                (WM_RBUTTONUP, MK_LBUTTON, 24, 34),
                (WM_LBUTTONUP, 0, 26, 36),
            ]
        );
    }

    #[test]
    fn scroll_wheel_up_and_down_emit_120_on_press_only() {
        let mut mouse = MouseState::default();
        let seq = [
            // Hold Left button so we also verify button mask stays in wheel wParam low word.
            xcb_button_press_event_t {
                response_type: XCB_BUTTON_PRESS,
                detail: XCB_BUTTON_INDEX_1,
                event_x: 100,
                event_y: 50,
                ..Default::default()
            },
            xcb_button_press_event_t {
                response_type: XCB_BUTTON_PRESS,
                detail: XCB_BUTTON_INDEX_4,
                event_x: 100,
                event_y: 50,
                state: XCB_BUTTON_MASK_1,
                ..Default::default()
            },
            // X11 always follows wheel press with a matching release; must be ignored.
            xcb_button_press_event_t {
                response_type: XCB_BUTTON_RELEASE,
                detail: XCB_BUTTON_INDEX_4,
                event_x: 100,
                event_y: 50,
                state: XCB_BUTTON_MASK_1,
                ..Default::default()
            },
            xcb_button_press_event_t {
                response_type: XCB_BUTTON_PRESS,
                detail: XCB_BUTTON_INDEX_5,
                event_x: 105,
                event_y: 55,
                state: XCB_BUTTON_MASK_1,
                ..Default::default()
            },
            xcb_button_press_event_t {
                response_type: XCB_BUTTON_RELEASE,
                detail: XCB_BUTTON_INDEX_5,
                event_x: 105,
                event_y: 55,
                state: XCB_BUTTON_MASK_1,
                ..Default::default()
            },
        ];

        for ev in &seq {
            assert!(translate_xcb_pointer_event(&ev.to_bytes(), &mut mouse));
        }

        assert_eq!(
            mouse.take_pending(),
            vec![
                (WM_LBUTTONDOWN, MK_LBUTTON, 100, 50),
                (WM_MOUSEWHEEL, wheel_wparam(120, MK_LBUTTON), 100, 50),
                (WM_MOUSEWHEEL, wheel_wparam(-120, MK_LBUTTON), 105, 55),
            ]
        );
    }

    #[test]
    fn horizontal_wheel_details_6_and_7_emit_hwheel_on_press_only() {
        let mut mouse = MouseState::default();
        let seq = [
            xcb_button_press_event_t {
                response_type: XCB_BUTTON_PRESS,
                detail: XCB_BUTTON_INDEX_6,
                event_x: 40,
                event_y: 60,
                ..Default::default()
            },
            xcb_button_press_event_t {
                response_type: XCB_BUTTON_RELEASE,
                detail: XCB_BUTTON_INDEX_6,
                event_x: 40,
                event_y: 60,
                ..Default::default()
            },
            xcb_button_press_event_t {
                response_type: XCB_BUTTON_PRESS,
                detail: XCB_BUTTON_INDEX_7,
                event_x: 45,
                event_y: 65,
                ..Default::default()
            },
            xcb_button_press_event_t {
                response_type: XCB_BUTTON_RELEASE,
                detail: XCB_BUTTON_INDEX_7,
                event_x: 45,
                event_y: 65,
                ..Default::default()
            },
        ];

        for ev in &seq {
            assert!(translate_xcb_pointer_event(&ev.to_bytes(), &mut mouse));
        }

        assert_eq!(
            mouse.take_pending(),
            vec![
                (WM_MOUSEHWHEEL, wheel_wparam(-120, 0), 40, 60),
                (WM_MOUSEHWHEEL, wheel_wparam(120, 0), 45, 65),
            ]
        );
    }

    #[test]
    fn send_event_high_bit_0x80_is_masked_with_0x7f() {
        let mut mouse = MouseState::default();

        let enter = xcb_enter_notify_event_t {
            response_type: XCB_ENTER_NOTIFY | XCB_SEND_EVENT_BIT,
            event_x: 12,
            event_y: 34,
            ..Default::default()
        };
        let motion = xcb_motion_notify_event_t {
            response_type: XCB_MOTION_NOTIFY | XCB_SEND_EVENT_BIT,
            event_x: 56,
            event_y: 78,
            ..Default::default()
        };
        let press = xcb_button_press_event_t {
            response_type: XCB_BUTTON_PRESS | XCB_SEND_EVENT_BIT,
            detail: XCB_BUTTON_INDEX_3,
            event_x: 56,
            event_y: 78,
            ..Default::default()
        };
        let release = xcb_button_press_event_t {
            response_type: XCB_BUTTON_RELEASE | XCB_SEND_EVENT_BIT,
            detail: XCB_BUTTON_INDEX_3,
            event_x: 56,
            event_y: 78,
            state: XCB_BUTTON_MASK_3,
            ..Default::default()
        };
        let leave = xcb_leave_notify_event_t {
            response_type: XCB_LEAVE_NOTIFY | XCB_SEND_EVENT_BIT,
            event_x: -1,
            event_y: -1,
            ..Default::default()
        };

        assert!(matches!(
            decode_xcb_pointer_event(&motion.to_bytes()),
            Some(XcbPointerEvent::MotionNotify(_))
        ));
        assert!(translate_xcb_pointer_event(&enter.to_bytes(), &mut mouse));
        assert!(translate_xcb_pointer_event(&motion.to_bytes(), &mut mouse));
        assert!(translate_xcb_pointer_event(&press.to_bytes(), &mut mouse));
        assert!(translate_xcb_pointer_event(&release.to_bytes(), &mut mouse));
        assert!(translate_xcb_pointer_event(&leave.to_bytes(), &mut mouse));

        assert_eq!(
            mouse.take_pending(),
            vec![
                (WM_MOUSEMOVE, 0, 12, 34),
                (WM_MOUSEMOVE, 0, 56, 78),
                (WM_RBUTTONDOWN, MK_RBUTTON, 56, 78),
                (WM_RBUTTONUP, 0, 56, 78),
            ]
        );
    }

    #[test]
    fn enter_and_leave_notify_sync_state_cleanly() {
        let mut mouse = MouseState::default();
        let enter = xcb_enter_notify_event_t {
            response_type: XCB_ENTER_NOTIFY,
            event_x: 80,
            event_y: 90,
            state: XCB_BUTTON_MASK_1 | XCB_MOD_MASK_CONTROL,
            ..Default::default()
        };
        assert!(translate_xcb_crossing_event(&enter, &mut mouse));
        assert_eq!(mouse.buttons(), MK_LBUTTON);
        assert_eq!(
            mouse.take_pending(),
            vec![(WM_MOUSEMOVE, MK_LBUTTON | MK_CONTROL, 80, 90)]
        );

        let leave = xcb_leave_notify_event_t {
            response_type: XCB_LEAVE_NOTIFY,
            event_x: -4,
            event_y: 90,
            ..Default::default()
        };
        assert!(translate_xcb_crossing_event(&leave, &mut mouse));
        assert_eq!(mouse.position(), (80, 90));
        assert_eq!(mouse.buttons(), MK_LBUTTON);
        assert!(mouse.take_pending().is_empty());
    }

    #[test]
    fn negative_and_clamped_coordinates() {
        let mut mouse = MouseState::default();

        // Negative X11 coordinates (e.g. pointer dragged past top-left during button grab).
        let drag = xcb_motion_notify_event_t {
            response_type: XCB_MOTION_NOTIFY,
            event_x: -42,
            event_y: -12,
            state: XCB_BUTTON_MASK_1,
            ..Default::default()
        };
        assert!(translate_xcb_motion_event(&drag, &mut mouse));

        // Signed 16-bit extremes round-trip without wrapping.
        let extremes = xcb_button_press_event_t {
            response_type: XCB_BUTTON_PRESS,
            detail: XCB_BUTTON_INDEX_1,
            event_x: i16::MIN,
            event_y: i16::MAX,
            ..Default::default()
        };
        assert!(translate_xcb_button_event(&extremes, &mut mouse));

        // Out-of-range i32 pixel coordinates clamp cleanly to [i16::MIN, i16::MAX].
        mouse.motion_px(-100_000, 100_000);

        assert_eq!(
            mouse.take_pending(),
            vec![
                (WM_MOUSEMOVE, MK_LBUTTON, -42, -12),
                (
                    WM_LBUTTONDOWN,
                    MK_LBUTTON,
                    i32::from(i16::MIN),
                    i32::from(i16::MAX),
                ),
                (
                    WM_MOUSEMOVE,
                    MK_LBUTTON,
                    i32::from(i16::MIN),
                    i32::from(i16::MAX),
                ),
            ]
        );
    }

    #[test]
    fn unknown_button_details_and_non_pointer_events_are_ignored() {
        let mut mouse = MouseState::default();
        mouse.motion_px(10, 20);
        let _ = mouse.take_pending();

        for detail in [0u8, 8, 9, 255] {
            for response_type in [XCB_BUTTON_PRESS, XCB_BUTTON_RELEASE] {
                let ev = xcb_button_press_event_t {
                    response_type,
                    detail,
                    event_x: 500,
                    event_y: 600,
                    ..Default::default()
                };
                assert!(translate_xcb_pointer_event(&ev.to_bytes(), &mut mouse));
            }
        }
        assert_eq!(mouse.position(), (10, 20));
        assert_eq!(mouse.buttons(), 0);
        assert!(mouse.take_pending().is_empty());

        for non_pointer in [0u8, 2, 3, 22, 33, 2 | XCB_SEND_EVENT_BIT] {
            let mut raw = [0u8; 32];
            raw[0] = non_pointer;
            assert!(decode_xcb_pointer_event(&raw).is_none());
            assert!(!translate_xcb_pointer_event(&raw, &mut mouse));
        }
        assert!(mouse.take_pending().is_empty());
    }

    #[test]
    fn state_modifier_and_button_masks_map_cleanly() {
        let mut mouse = MouseState::default();
        let motion = xcb_motion_notify_event_t {
            response_type: XCB_MOTION_NOTIFY,
            event_x: 11,
            event_y: 22,
            state: XCB_MOD_MASK_SHIFT | XCB_MOD_MASK_CONTROL | XCB_BUTTON_MASK_3,
            ..Default::default()
        };
        assert!(translate_xcb_typed_pointer_event(
            XcbPointerEvent::MotionNotify(motion),
            &mut mouse
        ));

        let release_left = xcb_button_press_event_t {
            response_type: XCB_BUTTON_RELEASE,
            detail: XCB_BUTTON_INDEX_1,
            event_x: 11,
            event_y: 22,
            state: XCB_BUTTON_MASK_1 | XCB_MOD_MASK_SHIFT,
            ..Default::default()
        };
        assert!(translate_xcb_typed_pointer_event(
            XcbPointerEvent::ButtonRelease(release_left),
            &mut mouse
        ));

        assert_eq!(
            mouse.take_pending(),
            vec![
                (WM_MOUSEMOVE, MK_RBUTTON | MK_SHIFT | MK_CONTROL, 11, 22),
                (WM_LBUTTONUP, MK_SHIFT, 11, 22),
            ]
        );
    }
}
