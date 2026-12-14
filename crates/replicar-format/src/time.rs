//! Frames and ticks (docs/glossary.md, "Time").
//!
//! Three scales that must not be mixed, each its own type: a replay frame (`FrameIndex`), the replay's
//! 120 Hz timeline (`ReplayTick`) and RocketSim's own tick count (`SimTick`), which advances only while the
//! match is simulated and so falls behind the replay tick at every pause.

use std::fmt;

/// Ticks per second, RocketSim's physics rate and the server's.
pub const TICKS_PER_SECOND: u32 = 120;

macro_rules! tick_type {
    ($($(#[$m:meta])* pub struct $n:ident($t:ty) => $l:literal;)*) => {$(
        $(#[$m])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
        pub struct $n(pub $t);
        impl fmt::Display for $n {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { write!(f, concat!($l, " {}"), self.0) }
        }
    )*};
}

tick_type! {
    /// A replay frame: its index in the replay, counted from 0 (`frame`).
    pub struct FrameIndex(u32) => "frame";
    /// A point on the replay's 120 Hz timeline: replay time since the first frame, in ticks, rounded
    /// (`replay_tick`). Pauses and goal replays included.
    pub struct ReplayTick(u32) => "replay tick";
    /// RocketSim's arena tick count (`sim_tick`).
    pub struct SimTick(u64) => "sim tick";
}

impl FrameIndex {
    /// The index as a `usize`, for indexing per-frame vectors.
    #[must_use]
    pub fn get(self) -> usize {
        self.0 as usize
    }
}

impl ReplayTick {
    /// The tick of a moment `seconds` after the first frame, rounded to the nearest tick (half away from
    /// zero); a negative or non-finite elapsed time gives `None`.
    #[must_use]
    pub fn from_elapsed_seconds(seconds: f64) -> Option<Self> {
        if !seconds.is_finite() || seconds < 0.0 {
            return None;
        }
        let ticks = (seconds * f64::from(TICKS_PER_SECOND)).round();
        (ticks <= f64::from(u32::MAX)).then_some(Self(ticks as u32))
    }

    /// Ticks from `earlier` to `self`, or 0 when `earlier` is not earlier.
    #[must_use]
    pub fn ticks_since(self, earlier: Self) -> u32 {
        self.0.saturating_sub(earlier.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn elapsed_seconds_and_ticks_since() {
        macro_rules! chk { ($($s:expr => $e:expr);* $(;)?) => { $(assert_eq!(ReplayTick::from_elapsed_seconds($s), $e.map(ReplayTick));)* }; }
        chk! { 0.0 => Some(0); 1.0 => Some(120); 1.0 / 60.0 => Some(2); 0.5 / 120.0 => Some(1); -0.1 => None; f64::NAN => None; }
        assert_eq!(
            (
                ReplayTick(10).ticks_since(ReplayTick(4)),
                ReplayTick(4).ticks_since(ReplayTick(10))
            ),
            (6, 0)
        );
    }
}
