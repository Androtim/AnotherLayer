use super::*;
use std::mem::{align_of, offset_of, size_of};
use std::sync::Mutex;

#[test]
fn effect_matches_linux_uapi() {
    assert_eq!((size_of::<Effect>(), align_of::<Effect>()), (48, 8));
    assert_eq!(offset_of!(Effect, id), 2);
    assert_eq!(offset_of!(Effect, length), 10);
    assert_eq!(offset_of!(Effect, strong), 16);
    assert_eq!(offset_of!(Effect, weak), 18);
    assert_eq!(crate::evdev::LINUX_INPUT_EVENT_BYTES, 24);
}

#[derive(Default)]
struct Log {
    uploads: Vec<Effect>,
    writes: Vec<[u8; 24]>,
    erased: Vec<i16>,
    disconnected: bool,
    upload_error: Option<ErrorKind>,
    write_result: Option<io::Result<usize>>,
    erase_error: Option<ErrorKind>,
}

struct Pad {
    bus: u8,
    id: i16,
    slots: i32,
    log: Mutex<Log>,
}

impl Pad {
    fn new(bus: u8, id: i16) -> Self {
        Self {
            bus,
            id,
            slots: 16,
            log: Mutex::default(),
        }
    }
}

impl Output for Pad {
    fn capacity(&self) -> io::Result<i32> {
        if self.log.lock().unwrap().disconnected {
            return Err(ErrorKind::NotConnected.into());
        }
        Ok(self.slots)
    }

    fn identity(&self) -> io::Result<([u8; 256], [u8; 8])> {
        let mut name = [0; 256];
        name[..6].copy_from_slice(b"Pad\n\x1bX");
        Ok((name, [self.bus, 0, 0x34, 0x12, 0xcd, 0xab, 0, 0]))
    }

    fn upload(&self, effect: &mut Effect) -> io::Result<()> {
        let mut log = self.log.lock().unwrap();
        log.uploads.push(*effect);
        if let Some(e) = log.upload_error.take() {
            return Err(e.into());
        }
        effect.id = self.id;
        Ok(())
    }

    fn event(&self, bytes: &[u8; 24]) -> io::Result<usize> {
        let mut log = self.log.lock().unwrap();
        log.writes.push(*bytes);
        log.write_result.take().unwrap_or(Ok(24))
    }

    fn erase(&self, id: i16) -> io::Result<()> {
        let mut log = self.log.lock().unwrap();
        log.erased.push(id);
        log.erase_error.take().map_or(Ok(()), |e| Err(e.into()))
    }
}

#[test]
fn unknown_usb_and_bluetooth_pads_update_one_effect_in_place() {
    for (bus, id) in [(3, 0), (5, 7)] {
        let pad = Arc::new(Pad::new(bus, id));
        let mut device = RumbleDevice::bind(pad.clone()).unwrap();
        let name = device.identity().unwrap();
        assert!(name.contains(&format!("bus={bus:04x} VID:PID=1234:abcd capacity=16")));
        assert!(!name.chars().any(char::is_control));
        device.upload(0, 0, 0).unwrap();
        assert!(device.start().is_err());
        device.upload(65535, 0, 250).unwrap();
        device.start().unwrap();
        device.upload(0, 65535, 1000).unwrap();
        device.start().unwrap();
        device.upload(0, 0, 1000).unwrap();
        device.release().unwrap();
        drop(device);
        let log = pad.log.lock().unwrap();
        let [a, b] = log.uploads[..] else { panic!() };
        assert_eq!(
            (a.id, a.kind, a.length, a.strong, a.weak),
            (-1, 0x50, 250, 65535, 0)
        );
        assert_eq!(
            (b.id, b.kind, b.length, b.strong, b.weak),
            (id, 0x50, 1000, 0, 65535)
        );
        assert_eq!(log.writes.len(), 4);
        for (event, value) in log.writes.iter().zip([1, 1, 0, 0]) {
            assert_eq!(event[..16], [0; 16]);
            assert_eq!(event[16..], [0x15, 0, id as u8, 0, value, 0, 0, 0]);
        }
        assert_eq!(log.erased, [id]);
    }
}

#[test]
fn missing_slots_disconnect_and_invalid_requests_never_start() {
    let empty = Pad {
        slots: 0,
        ..Pad::new(3, 0)
    };
    assert!(RumbleDevice::bind(Arc::new(empty)).is_err());
    let pad = Arc::new(Pad::new(3, 0x60));
    let mut device = RumbleDevice::bind(pad.clone()).unwrap();
    for length in [0, 32768] {
        assert!(device.upload(1, 1, length).is_err());
    }
    pad.log.lock().unwrap().disconnected = true;
    assert!(device.upload(1, 1, 1).is_err());
    assert!(pad.log.lock().unwrap().uploads.is_empty());
    pad.log.lock().unwrap().disconnected = false;
    assert!(device.upload(1, 1, 1).is_err());
    assert!(device.start().is_err());
    assert!(pad.log.lock().unwrap().writes.is_empty());
}

#[test]
fn failed_start_and_stop_still_erase_and_drop_retries_failed_erase() {
    let pad = Arc::new(Pad::new(3, 0));
    let mut device = RumbleDevice::bind(pad.clone()).unwrap();
    pad.log.lock().unwrap().upload_error = Some(ErrorKind::WouldBlock);
    assert_eq!(
        device.upload(1, 1, 1).unwrap_err().kind(),
        ErrorKind::WouldBlock
    );
    assert!(device.start().is_err());
    device.upload(1, 1, 1).unwrap();
    pad.log.lock().unwrap().write_result = Some(Ok(12));
    assert_eq!(device.start().unwrap_err().kind(), ErrorKind::WriteZero);
    pad.log.lock().unwrap().write_result = Some(Err(ErrorKind::BrokenPipe.into()));
    assert_eq!(device.release().unwrap_err().kind(), ErrorKind::BrokenPipe);
    assert_eq!(pad.log.lock().unwrap().erased, [0]);
    device.upload(1, 1, 1).unwrap();
    pad.log.lock().unwrap().erase_error = Some(ErrorKind::WouldBlock);
    assert_eq!(device.release().unwrap_err().kind(), ErrorKind::WouldBlock);
    drop(device);
    assert_eq!(pad.log.lock().unwrap().erased, [0, 0, 0]);
}

#[test]
fn interrupted_operations_have_a_retry_limit() {
    let mut attempts = 0;
    let err = retry::<()>(|| {
        attempts += 1;
        Err(ErrorKind::Interrupted.into())
    })
    .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::Interrupted);
    assert_eq!(attempts, 4);
    let pad = Arc::new(Pad::new(3, 1));
    let mut device = RumbleDevice::bind(pad.clone()).unwrap();
    pad.log.lock().unwrap().upload_error = Some(ErrorKind::Interrupted);
    device.upload(1, 1, 1).unwrap();
    assert_eq!(pad.log.lock().unwrap().uploads.len(), 2);
}
