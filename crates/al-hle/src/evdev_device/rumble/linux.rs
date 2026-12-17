//! Linux x86_64/aarch64 evdev force feedback ioctls.
// Spec: https://docs.kernel.org/userspace-api/ioctl/ioctl-decoding.html
// Spec: https://github.com/torvalds/linux/blob/master/include/uapi/linux/input.h
use super::super::{
    capability_has_bit,
    snapshot::{gamepad_axes, query},
};
use super::*;
use std::ffi::{c_int, c_ulong};
use std::fs::File;
use std::io::Write;
use std::os::{fd::AsRawFd, unix::fs::OpenOptionsExt};

extern "C" {
    fn ioctl(fd: c_int, request: c_ulong, ...) -> c_int;
}

const fn write_request(number: u8, size: usize) -> c_ulong {
    (1 << 30) | ((size as c_ulong) << 16) | ((b'E' as c_ulong) << 8) | number as c_ulong
}

const UPLOAD: c_ulong = write_request(0x80, std::mem::size_of::<Effect>());
const ERASE: c_ulong = write_request(0x81, std::mem::size_of::<c_int>());

pub(super) fn open_binding(node: &Path, fallback: bool) -> io::Result<Binding> {
    // Spec: https://github.com/torvalds/linux/blob/master/include/uapi/asm-generic/fcntl.h
    let open = |write| {
        retry(|| {
            File::options()
                .read(true)
                .write(write)
                .custom_flags(0o4000)
                .open(node)
        })
    };
    let (file, access) = match open(true) {
        Ok(file) => (file, Ok(())),
        Err(e) if fallback => (
            open(false)?,
            Err(io::Error::new(
                e.kind(),
                format!("read-only input (read/write open failed: {e})"),
            )),
        ),
        Err(e) => return Err(e),
    };
    gamepad_axes(&file)?;
    let file = Arc::new(file);
    Ok(Binding {
        reader: EvdevReader {
            file: file.clone(),
            decoder: Default::default(),
        },
        output: access.map(|()| file as Arc<dyn Output>),
    })
}

fn check_ff(events: u64, effects: impl FnOnce() -> io::Result<u128>) -> io::Result<()> {
    if !capability_has_bit(&[events], 0x15) {
        return Err(io::Error::new(ErrorKind::Unsupported, "missing EV_FF"));
    }
    if effects()? & (1 << 0x50) == 0 {
        return Err(io::Error::new(ErrorKind::Unsupported, "missing FF_RUMBLE"));
    }
    Ok(())
}

impl Output for File {
    fn capacity(&self) -> io::Result<i32> {
        let events = u64::from_ne_bytes(query(self, 0x20)?);
        check_ff(events, || query(self, 0x20 + 0x15).map(u128::from_ne_bytes))?;
        Ok(i32::from_ne_bytes(query(self, 0x84)?))
    }

    fn identity(&self) -> io::Result<([u8; 256], [u8; 8])> {
        Ok((query(self, 0x06)?, query(self, 0x02)?))
    }

    fn upload(&self, effect: &mut Effect) -> io::Result<()> {
        // SAFETY: File owns the fd. EVIOCSFF reads the initialized ff_effect and
        // writes the assigned ID through this live, exclusive pointer.
        if unsafe { ioctl(self.as_raw_fd(), UPLOAD, effect as *mut Effect) } < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    fn event(&self, bytes: &[u8; 24]) -> io::Result<usize> {
        let mut file = self;
        file.write(bytes)
    }

    fn erase(&self, id: i16) -> io::Result<()> {
        // SAFETY: EVIOCRMFF takes a scalar effect number on this live fd.
        if unsafe { ioctl(self.as_raw_fd(), ERASE, id as c_ulong) } < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn write_ioctls_use_the_linux_uapi_layout() {
        assert_eq!(UPLOAD, 0x40304580);
        assert_eq!(ERASE, 0x40044581);
    }

    #[test]
    fn only_a_gamepad_with_rumble_passes_both_checks() {
        use super::super::super::snapshot::validate_gamepad;
        use crate::evdev::BTN_SOUTH;
        let mut keys = [0; 9];
        keys[usize::from(BTN_SOUTH / 64)] = 1 << (BTN_SOUTH % 64);
        let valid = |keys: &[u64], events, effects| {
            validate_gamepad(keys, 3)?;
            check_ff(events, || Ok(effects))
        };
        let rumble = 1 << 0x50;
        assert!(valid(&keys, 1 << 0x15, rumble).is_ok());
        assert!(valid(&keys, 0, rumble)
            .unwrap_err()
            .to_string()
            .contains("EV_FF"));
        assert!(valid(&keys, 1 << 0x15, 1 << 0x51)
            .unwrap_err()
            .to_string()
            .contains("FF_RUMBLE"));
        assert!(valid(&[], 1 << 0x15, rumble).is_err());
        keys[0] = 1 << 30;
        assert!(valid(&keys, 1 << 0x15, rumble).is_err());
    }
}
