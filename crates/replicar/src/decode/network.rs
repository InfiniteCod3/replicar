//! The decoded network feed: per frame, every value read from the replay with last-change frame.

use std::collections::BTreeMap;

use replicar_format::{FrameIndex, Team};

macro_rules! pstructs {
    ($($(#[$m:meta])* pub struct $N:ident { $($f:ident : $t:ty);* $(;)? })*) => {
        $($(#[$m])* pub struct $N { $(pub $f: $t,)* })*
    };
}

macro_rules! newtype {
    ($($(#[$m:meta])+ $s:ident($t:ty);)+) => { $($(#[$m])+ pub struct $s(pub $t);)+ };
}
newtype!(
    /// A replay actor id (reused across actor lifetimes).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)] ActorId(i32);
    /// A player's identity across the replay.
    #[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)] PlayerKey(String);
);

pstructs! {
    /// One car actor from its creation to its deletion.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub struct CarLife { actor: ActorId; created: FrameIndex }
}

/// Where a network value comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValueSource {
    Replay,
    InferredMatchStart,
}

/// A value with the frame of its last change.
#[derive(Debug, Clone, PartialEq)]
pub struct NetworkValue<T> {
    pub value: T,
    pub frame: FrameIndex,
    pub source: ValueSource,
}

impl<T> NetworkValue<T> {
    pub(super) fn replay(value: T, frame: FrameIndex) -> Self {
        Self {
            value,
            frame,
            source: ValueSource::Replay,
        }
    }
}

pstructs! {
    /// The last rigid-body update of the ball or a car.
    #[derive(Debug, Clone, Default, PartialEq)]
    pub struct NetworkBody {
        position: Option<NetworkValue<[f32; 3]>>; rotation: Option<NetworkValue<[f32; 4]>>;
        linear_velocity: Option<NetworkValue<[f32; 3]>>;
        angular_velocity_raw: Option<NetworkValue<[f32; 3]>>;
        sleeping: Option<NetworkValue<bool>>;
    }
    /// Where the replay creates a car, carried until its first rigid-body update.
    #[derive(Debug, Clone, PartialEq)]
    pub struct SpawnPose { position: [f32; 3]; rotation: Option<[f32; 4]>; frame: FrameIndex }
    /// A car's controls and action counters as the replay sends them.
    #[derive(Debug, Clone, Default, PartialEq)]
    pub struct NetworkInputs {
        throttle: Option<NetworkValue<f32>>; steer: Option<NetworkValue<f32>>;
        handbrake: Option<NetworkValue<bool>>; boost_active_raw: Option<NetworkValue<u8>>;
        jump_active_raw: Option<NetworkValue<u8>>;
        double_jump_active_raw: Option<NetworkValue<u8>>;
        dodge_active_raw: Option<NetworkValue<u8>>;
        dodge_torque_raw: Option<NetworkValue<[f32; 3]>>;
        flip_car_active_raw: Option<NetworkValue<u8>>;
    }
    /// A car actor in a frame.
    #[derive(Debug, Clone, PartialEq)]
    pub struct NetworkCar {
        life: CarLife; player: Option<PlayerKey>; player_link_active: bool;
        team: Option<Team>; body_product_id: Option<NetworkValue<u32>>; body: NetworkBody;
        boost: Option<NetworkValue<f32>>; boost_raw: Option<NetworkValue<u8>>;
        inputs: NetworkInputs; spawn_pose: Option<SpawnPose>;
    }
}

macro_rules! player_stats {
    ($($f:ident)*) => {
        /// A player's match statistics as the replay sends them.
        #[derive(Debug, Clone, Default, PartialEq)]
        pub struct PlayerStats { $(pub $f: Option<NetworkValue<i32>>,)* }
    };
}
player_stats!(
    match_score goals assists saves shots demolitions epic_saves clears centers aerial_hits
    first_touches crossbar_hits bicycle_hits juggle_hits flip_resets times_demolished
);

macro_rules! game_states {
    ($($v:ident => $lit:literal)*) => {
        /// The game event's state name.
        #[derive(Debug, Clone, PartialEq, Eq)]
        pub enum GameState { $($v,)* Other(String) }
        impl GameState {
            pub(super) fn from_name(name: &str) -> Self {
                match name { $($lit => Self::$v,)* o => Self::Other(o.to_owned()) }
            }
            /// The name the replay uses.
            #[must_use]
            pub fn name(&self) -> &str { match self { $(Self::$v => $lit,)* Self::Other(n) => n } }
        }
    };
}
game_states! {
    WaitingForPlayers => "WaitingForPlayers" PreGame => "PreGame" Countdown => "Countdown"
    Active => "Active" PostGoalScored => "PostGoalScored" ReplayPlayback => "ReplayPlayback"
}

/// How the replay reported a demolition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DemolitionReport {
    Extended,
    Plain,
    GoalExplosion,
}

/// Something the replay reports in a frame.
#[derive(Debug, Clone, PartialEq)]
pub enum NetworkEvent {
    GoalScoredOn {
        team: Team,
    },
    Demolition {
        report: DemolitionReport,
        attacker_car: Option<ActorId>,
        victim_car: Option<ActorId>,
        attacker_player: Option<ActorId>,
        self_demolition: bool,
        attacker_velocity_raw: [f32; 3],
        victim_velocity_raw: [f32; 3],
        repeat: bool,
    },
    FlipReset {
        car: ActorId,
        count: i32,
    },
}

pstructs! {
    /// A player in a frame.
    #[derive(Debug, Clone, PartialEq)]
    pub struct NetworkPlayer {
        actor: ActorId; key: PlayerKey; name: Option<String>; team: Option<Team>;
        body_product_ids: [Option<NetworkValue<u32>>; 2]; stats: PlayerStats;
        ping_raw: Option<NetworkValue<u8>>;
    }
    /// A boost pad record as the replay sends it.
    #[derive(Debug, Clone, PartialEq)]
    pub struct PadRecord {
        pad: ActorId; pad_name: Option<String>; instigator_car: Option<ActorId>;
        picked_up_raw: u8; repeat: bool;
    }
    /// One replay frame of the network feed.
    #[derive(Debug, Clone, PartialEq)]
    pub struct NetworkFrame {
        index: FrameIndex; time: f32; delta: f32; ball: Option<NetworkBody>;
        cars: Vec<NetworkCar>; players: Vec<NetworkPlayer>;
        team_scores: [Option<NetworkValue<i32>>; 2];
        seconds_remaining: Option<NetworkValue<i32>>; overtime: Option<NetworkValue<bool>>;
        game_state: Option<NetworkValue<GameState>>; events: Vec<NetworkEvent>;
        pad_records: Vec<PadRecord>;
    }
    /// The replay header's facts the reconstruction uses.
    #[derive(Debug, Clone, PartialEq)]
    pub struct ReplayHeader {
        game_type: String; levels: Vec<String>; final_scores: [Option<i32>; 2];
        counted_stats: Vec<replicar_format::StatKind>;
    }
    /// What the decoder noticed about the replay.
    #[derive(Debug, Clone, Default, PartialEq, serde::Serialize)]
    pub struct DecodeDiagnostics {
        repeated_actor_announcements: usize; actor_class_replacements: usize;
        unknown_actor_updates: usize; unlinked_car_frames: usize; map_name: Option<String>;
        game_settings: BTreeMap<String, Vec<String>>; nonstandard_notes: Vec<String>;
        player_key_changes: usize; players_deleted_with_cars: usize;
        replacement_cars_linked: usize; replacement_cars_linked_after_creation: usize;
        non_monotonic_frame_times: usize;
    }
    /// A replay's decoded network feed.
    #[derive(Debug, Clone, PartialEq)]
    pub struct NetworkReplay {
        header: ReplayHeader; frames: Vec<NetworkFrame>; diagnostics: DecodeDiagnostics;
    }
}

impl NetworkFrame {
    /// The car that currently stands for each player, ordered by actor id.
    #[must_use]
    pub fn current_cars(&self) -> Vec<&NetworkCar> {
        let mut by_pl: BTreeMap<&PlayerKey, &NetworkCar> = BTreeMap::new();
        let prio = |c: &NetworkCar| {
            (
                c.player_link_active,
                c.life.created,
                c.body
                    .position
                    .as_ref()
                    .is_some_and(|p| p.frame == self.index),
            )
        };
        for c in &self.cars {
            let Some(k) = c.player.as_ref() else { continue };
            match by_pl.get_mut(k) {
                Some(cur) if prio(c) > prio(cur) => *cur = c,
                None => {
                    by_pl.insert(k, c);
                }
                _ => {}
            }
        }
        let mut cars: Vec<_> = by_pl.into_values().collect();
        cars.sort_by_key(|c| c.life.actor);
        cars
    }
}
