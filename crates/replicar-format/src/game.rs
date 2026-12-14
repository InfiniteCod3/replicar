//! The game's named states as the file stores them (docs/glossary.md, "Clock phase", "Period", "Car status",
//! "Future group"). Each is a dictionary-encoded string column; `name` is the string.

macro_rules! named_enum {
    ($(#[$m:meta])* pub enum $n:ident $(, derives: [$($e:ident),*])? { $($(#[$vm:meta])* $v:ident => $s:literal),* $(,)? }) => {
        $(#[$m])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash $($(, $e)*)?)]
        pub enum $n { $($(#[$vm])* $v,)* }
        impl $n {
            /// Every value, in the order of the file's dictionary.
            pub const ALL: &'static [Self] = &[$(Self::$v),*];
            /// The value as the file stores it.
            #[must_use]
            pub fn name(self) -> &'static str { match self { $(Self::$v => $s),* } }
            /// The value of a stored name.
            #[must_use]
            pub fn from_name(name: &str) -> Option<Self> { match name { $($s => Some(Self::$v),)* _ => None } }
        }
    };
}

named_enum! {
    /// `regulation` or `overtime`.
    pub enum Period { Regulation => "regulation", Overtime => "overtime" }
}

named_enum! {
    /// Where the match clock is.
    pub enum ClockPhase {
        Pregame => "pregame", Countdown => "countdown",
        /// Cars released, the clock held until the first touch.
        Kickoff => "kickoff", Running => "running",
        /// Regulation at 0, waiting for the ball to touch the ground.
        Expired => "expired",
        /// The ball touched the ground after expiry: the game ends or goes to overtime.
        Decided => "decided",
        /// Goal celebration and goal replay.
        GoalPause => "goal_pause", Other => "other",
    }
}

named_enum! {
    /// How a play segment ends.
    pub enum SegmentEnd {
        BlueGoal => "blue_goal", OrangeGoal => "orange_goal",
        /// Regulation ran out: the segment's last frame has the clock expired or decided.
        TimeExpired => "time_expired",
        /// The replay stops during play, so the end is unknown.
        ReplayEnded => "replay_ended",
        /// Play stopped some other way.
        Other => "other",
    }
}

named_enum! {
    /// A match statistic the game counts per player (docs/glossary.md, "Stat event"). The ones from `EpicSave` on
    /// are counted only by the builds since September 2026.
    pub enum StatKind, derives: [PartialOrd, Ord] {
        Goal => "goal", Assist => "assist", Save => "save", Shot => "shot", Demolition => "demolition",
        EpicSave => "epic_save", Clear => "clear", Center => "center", AerialHit => "aerial_hit",
        FirstTouch => "first_touch", CrossbarHit => "crossbar_hit", BicycleHit => "bicycle_hit",
        JuggleHit => "juggle_hit", FlipReset => "flip_reset", Demolished => "demolished",
    }
}

named_enum! {
    /// What set a car's pitch, yaw and roll in a frame (docs/glossary.md, "Controls source"). The replay does not carry
    /// them: every value but `Unset` is inferred.
    pub enum AirControlSource {
        /// Not inferred: 0. The car was on the ground at its last update (it may have left it since).
        Unset => "none",
        /// In the air without a fit: the steer as yaw (as roll with the handbrake), pitch 0.
        Steer => "steer",
        /// The air controls solved from the car's last two updates, decayed with the time since.
        Persisted => "persisted",
        /// The air controls solved for the interval to the car's next update (future-derived).
        Lookahead => "lookahead",
        /// A per-tick air schedule solved to the car's next update (future-derived).
        Schedule => "schedule",
        /// A jump or dodge press from this frame's action counters, with its direction.
        Press => "press",
        /// A fitted dodge press: the jump release before it, the press with its direction, then the flip cancel.
        Dodge => "dodge",
        /// A flipping car's fitted flip cancel as the pitch; yaw and roll as `Steer` or `Persisted`/`Lookahead`.
        FlipCancel => "flip_cancel",
    }
}

named_enum! {
    /// What set a car's throttle, steer, handbrake and boost in a frame.
    pub enum GroundControlSource {
        /// The replay's values, from the tick replicar infers they took effect.
        Network => "network",
        /// A fitted ground schedule (control timing or a jump) to the car's next update (future-derived).
        Schedule => "schedule",
        /// A fitted dodge press: the controls of the update it was planned at.
        Dodge => "dodge",
    }
}

named_enum! {
    /// A player's car in a frame.
    pub enum CarStatus {
        /// The player has no car in this frame.
        Absent => "absent", Active => "active",
        /// The car has had no update yet: shown at the announced spawn and kept out of collisions.
        Spawning => "spawning", Demolished => "demolished",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_name_reads_back() {
        macro_rules! check {
            ($($t:ty),*) => { $(for &v in <$t>::ALL { assert_eq!(<$t>::from_name(v.name()), Some(v)); })* };
        }
        check! { Period, ClockPhase, SegmentEnd, StatKind, AirControlSource, GroundControlSource, CarStatus }
        assert_eq!(Period::from_name("halftime"), None);
    }
}
