//! One row of a replicar file, as plain data (docs/glossary.md). The converter fills every group; the writer
//! keeps the ones asked for. Per-player values are indexed by the player index; `None` is unknown or not
//! applicable, never zero.

use crate::{
    AirControlSource, CarStatus, ClockPhase, FrameIndex, GroundControlSource, Period, SegmentEnd,
    StatKind,
};

pub_structs! {
    /// A rigid body: position (UU), velocity (UU/s), angular velocity (rad/s) and rotation (unit quaternion x, y,
    /// z, w with w >= 0).
    #[derive(Debug, Clone, Copy, PartialEq, Default)]
    pub struct Body { position: [f32; 3], velocity: [f32; 3], angular_velocity: [f32; 3], rotation: [f32; 4] }

    /// The ball.
    #[derive(Debug, Clone, Copy, PartialEq, Default)]
    pub struct Ball { body: Body, ticks_since_kickoff: u64 }

    /// A car's controls, in RocketSim's ranges.
    #[derive(Debug, Clone, Copy, PartialEq, Default)]
    pub struct Controls {
        throttle: f32, steer: f32, pitch: f32, yaw: f32, roll: f32,
        jump: bool, boost: bool, handbrake: bool,
    }

    /// The rest of RocketSim's car state: what restoring the state needs besides the body and controls. The
    /// wheels keep only whether each touches.
    #[derive(Debug, Clone, Copy, PartialEq, Default)]
    pub struct CarInternals {
        is_on_ground: bool, wheels_with_contact: [bool; 4], has_jumped: bool, has_double_jumped: bool,
        has_flipped: bool, flip_relative_torque: [f32; 3], jump_ticks: u32, flip_time: f32,
        is_flipping: bool, is_jumping: bool, air_time: f32, air_time_since_jump: f32,
        time_since_boosted: f32, is_boosting: bool, boosting_time: f32, is_supersonic: bool,
        supersonic_grace_timer: f32, handbrake_value: f32, is_auto_flipping: bool, auto_flip_timer: f32,
        auto_flip_torque_scale: f32, bump_cooldown_timer: f32,
        /// The sim tick of the car's last extra ball-hit impulse.
        last_extra_hit_tick: Option<u64>, world_contact_normal: Option<[f32; 3]>,
        is_demoed: bool, demo_respawn_timer: f32,
    }

    /// A player's car.
    #[derive(Debug, Clone, Copy, PartialEq, Default)]
    pub struct Car { body: Body, boost: f32, controls: Controls, previous_controls: Controls, internals: CarInternals }

    /// The `state` group of a frame.
    #[derive(Debug, Clone, PartialEq, Default)]
    pub struct State {
        ball: Ball,
        /// Per player: the car's status, whether replicar inferred it, and the car unless absent.
        car_status: Vec<CarStatus>, car_status_inferred: Vec<bool>, cars: Vec<Option<Car>>,
        /// Per player: what set the car's pitch, yaw and roll, and its throttle, steer, handbrake and boost (`None`
        /// without a car).
        air_controls_source: Vec<Option<AirControlSource>>,
        ground_controls_source: Vec<Option<GroundControlSource>>,
        /// Per boost pad of the header's pad layout: seconds until it is available again (0: available).
        pad_cooldowns: Vec<f32>,
    }
}

/// Something the replay reports (docs/glossary.md, "Event").
#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    Goal {
        scoring_team: u8,
        /// The players whose goal and assist counters went up for this goal (the assist can arrive a few frames
        /// later); `None` when no counter did.
        scorer: Option<u8>,
        assister: Option<u8>,
    },
    Demolition {
        attacker: Option<u8>,
        victim: Option<u8>,
        /// The report repeats one already seen (count only the others).
        repeat: bool,
        /// The demolition of a goal explosion.
        goal_explosion: bool,
    },
    FlipReset {
        player: Option<u8>,
    },
}

pub_structs! {
    /// A player's match statistic going up (docs/glossary.md, "Stat event"): the game's own count, seen in the frame
    /// the replay updates it.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct StatEvent { updated_frame: u32, kind: StatKind, player: u8, total: i32 }

    /// The ball's motion between two updates that no free flight explains (docs/glossary.md, "Ball contact").
    #[derive(Debug, Clone, PartialEq)]
    pub struct BallContact {
        replay_tick: u64, from_tick: u64, to_tick: u64,
        player: Option<u8>, gap: Option<f32>, velocity_residual: f32,
    }

    /// A boost pad the replay reports taken (docs/glossary.md, "Boost pickup").
    #[derive(Debug, Clone, PartialEq)]
    pub struct BoostPickup {
        pad: Option<u16>, is_big: Option<bool>, player: Option<u8>,
        verified: bool, suggested_player: Option<u8>, replay_tick: u64,
    }

    /// The `game` group of a frame.
    #[derive(Debug, Clone, PartialEq)]
    pub struct Game {
        period: Period, clock_phase: ClockPhase,
        seconds_remaining: Option<f32>, overtime_seconds: Option<f32>,
        /// Blue, orange; as the replay showed them at this frame.
        scores: [Option<i32>; 2],
        events: Vec<Event>, stat_events: Vec<StatEvent>,
        ball_contacts: Vec<BallContact>, boost_pickups: Vec<BoostPickup>,
    }

    /// The `updates` group of a frame (docs/glossary.md, "Updated", "Update tick").
    #[derive(Debug, Clone, PartialEq, Default)]
    pub struct Updates {
        ball_updated: bool, ball_update_tick: Option<u32>,
        ball_ticks_since_update: Option<u32>, ball_seconds_since_update: Option<f32>,
        car_updated: Vec<Option<bool>>, car_update_tick: Vec<Option<u32>>,
        car_ticks_since_update: Vec<Option<u32>>, car_seconds_since_update: Vec<Option<f32>>,
        /// Per player: the ping byte as the replay sends it.
        ping_raw: Vec<Option<u8>>,
    }

    /// The `future` group of a frame: future-derived, read from later frames of the same play segment.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct Future { segment_end: SegmentEnd, seconds_until_segment_end: f32 }

    /// One row: a replay frame's own tick, or a simulated tick between two frames (docs/glossary.md, "Tick row").
    /// A tick row belongs to the frame whose interval it is in (the frame that ends it): its state is simulated toward
    /// that frame's updates, and its game values are the previous frame's (what was known at the tick).
    #[derive(Debug, Clone, PartialEq)]
    pub struct Frame {
        frame: FrameIndex,
        /// The row is its frame's own tick (the state the replay frame shows), not a tick between frames.
        frame_row: bool,
        /// The play segment, `None` outside play.
        segment: Option<u32>,
        replay_time: f32, replay_tick: u32, sim_tick: u64,
        state: State, game: Game, updates: Updates,
        /// `None` outside play segments.
        future: Option<Future>,
    }
}
