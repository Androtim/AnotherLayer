//! One finite Linux FF effect per open gamepad. No path is retained for retries.
// Spec: https://docs.kernel.org/input/ff.html
use super::EvdevReader;
use al_core::AlError;
use std::io::{self, ErrorKind};
use std::path::Path;
use std::sync::Arc;

#[cfg(all(
    target_os = "linux",
    target_pointer_width = "64",
    target_endian = "little",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod linux;

// Spec: https://github.com/torvalds/linux/blob/master/include/uapi/linux/input.h
// ff_effect for FF_RUMBLE. Include the alignment gap and the unused union bytes.
#[derive(Default, Debug, Clone, Copy)]
#[repr(C, align(8))]
struct Effect {
    kind: u16,
    id: i16,
    direction: u16,
    trigger: [u16; 2],
    length: u16,
    delay: u16,
    gap: u16,
    strong: u16,
    weak: u16,
    unused: [u8; 28],
}

trait Output: Send + Sync {
    fn capacity(&self) -> io::Result<i32>;
    fn identity(&self) -> io::Result<([u8; 256], [u8; 8])>;
    fn upload(&self, effect: &mut Effect) -> io::Result<()>;
    fn event(&self, bytes: &[u8; 24]) -> io::Result<usize>;
    fn erase(&self, id: i16) -> io::Result<()>;
}

#[cfg(all(
    target_os = "linux",
    target_pointer_width = "64",
    target_endian = "little",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
use linux::open_binding;

#[cfg(not(all(
    target_os = "linux",
    target_pointer_width = "64",
    target_endian = "little",
    any(target_arch = "x86_64", target_arch = "aarch64")
)))]
fn open_binding(node: &Path, _fallback: bool) -> io::Result<Binding> {
    Err(io::Error::new(
        ErrorKind::Unsupported,
        format!("evdev rumble unavailable for {}", node.display()),
    ))
}

pub(super) fn retry<T>(mut call: impl FnMut() -> io::Result<T>) -> io::Result<T> {
    for _ in 0..3 {
        match call() {
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            result => return result,
        }
    }
    call()
}

struct Binding {
    reader: EvdevReader,
    output: io::Result<Arc<dyn Output>>,
}

impl EvdevReader {
    /// Bind once. An input-only binding never reopens the path to gain output.
    pub fn open_runtime(node: &Path) -> Result<(Self, Result<RumbleDevice, String>), AlError> {
        let binding = open_binding(node, true)?;
        Ok((
            binding.reader,
            binding
                .output
                .and_then(RumbleDevice::bind)
                .map_err(|e| e.to_string()),
        ))
    }
}

/// Single owner of the uploaded effect. Move to the output worker before uploading.
pub struct RumbleDevice {
    output: Arc<dyn Output>,
    capacity: i32,
    id: Option<i16>,
}

impl RumbleDevice {
    /// Rebind the same open device without copying ownership of an old effect.
    #[cfg(target_os = "linux")]
    pub(crate) fn fresh_owner(&self) -> Self {
        Self {
            output: self.output.clone(),
            capacity: self.capacity,
            id: None,
        }
    }

    /// Require a writable gamepad with FF_RUMBLE. Does not upload an effect.
    pub fn open(node: &Path) -> io::Result<Self> {
        Self::bind(open_binding(node, false)?.output?)
    }

    fn bind(output: Arc<dyn Output>) -> io::Result<Self> {
        let capacity = output.capacity()?;
        if capacity <= 0 {
            return Err(io::Error::new(ErrorKind::Unsupported, "no effect slots"));
        }
        Ok(Self {
            output,
            capacity,
            id: None,
        })
    }

    /// Read only the model and public bus/vendor/product fields from the open node.
    pub fn identity(&self) -> io::Result<String> {
        let (name, id) = self.output.identity()?;
        let len = name.iter().position(|&b| b == 0).unwrap_or(name.len());
        let name = String::from_utf8_lossy(&name[..len]);
        let word = |i| u16::from_ne_bytes([id[i], id[i + 1]]);
        Ok(format!(
            "{name:?} bus={:04x} VID:PID={:04x}:{:04x} capacity={}",
            word(0),
            word(2),
            word(4),
            self.capacity
        ))
    }

    /// Create or update one finite effect. Zero magnitudes mean stop.
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/xinput/ns-xinput-xinput_vibration
    pub fn upload(&mut self, left: u16, right: u16, duration_ms: u16) -> io::Result<()> {
        if (left, right) == (0, 0) {
            return self.stop();
        }
        if !(1..=32767).contains(&duration_ms) {
            return Err(ErrorKind::InvalidInput.into());
        }
        // The tester may have unplugged the device while confirming its identity.
        if self.id.is_none() && self.output.capacity()? != self.capacity {
            return Err(io::Error::other("effect capacity changed"));
        }
        let mut effect = Effect {
            kind: 0x50,
            id: self.id.unwrap_or(-1),
            length: duration_ms,
            strong: left,
            weak: right,
            ..Effect::default()
        };
        retry(|| self.output.upload(&mut effect))?;
        // FF_GAIN (0x60) and higher codes are reserved for device-wide commands.
        if !(0..0x60).contains(&effect.id)
            || i32::from(effect.id) >= self.capacity
            || self.id.is_some_and(|id| id != effect.id)
        {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                "invalid FF effect ID",
            ));
        }
        self.id = Some(effect.id);
        Ok(())
    }

    // Spec: https://github.com/torvalds/linux/blob/master/include/uapi/linux/input.h (input_event)
    fn play(&self, id: i16, value: i32) -> io::Result<()> {
        let mut bytes = [0; 24];
        bytes[16..18].copy_from_slice(&0x15u16.to_ne_bytes()); // EV_FF
        bytes[18..20].copy_from_slice(&id.to_ne_bytes());
        bytes[20..].copy_from_slice(&value.to_ne_bytes());
        if retry(|| self.output.event(&bytes))? != bytes.len() {
            return Err(io::Error::new(
                ErrorKind::WriteZero,
                "short EV_FF event write",
            ));
        }
        Ok(())
    }

    pub fn start(&mut self) -> io::Result<()> {
        self.play(self.id.ok_or(ErrorKind::InvalidInput)?, 1)
    }

    pub fn stop(&mut self) -> io::Result<()> {
        self.id.map_or(Ok(()), |id| self.play(id, 0))
    }

    /// Erase even if stopping failed. Keep ownership on erase failure for retry.
    pub fn release(&mut self) -> io::Result<()> {
        if let Some(id) = self.id {
            let stop = self.stop();
            retry(|| self.output.erase(id))?;
            self.id = None;
            stop
        } else {
            Ok(())
        }
    }
}

impl Drop for RumbleDevice {
    fn drop(&mut self) {
        let _ = self.release();
    }
}

#[cfg(test)]
mod tests;
