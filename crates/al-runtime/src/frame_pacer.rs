//! Closed-loop anti-stutter frame-pacing governor (`FramePacer`) for `30 / 60 / 120 FPS` targets.
//!
//! Re-exported from [`al_bench::frame_pacer`] so both `al-rhi` and `al-runtime` share the
//! identical adaptive timer & jitter telemetry engine.

pub use al_bench::frame_pacer::*;
