//! The file's header: JSON in the Parquet key-value metadata under `replicar` (docs/glossary.md, "replicar
//! file"). It says what the file is and what it holds, and has what is per replay rather than per frame.

use serde::{Deserialize, Serialize};

/// The file format's version: a reader refuses a file of a later version.
pub const FORMAT_VERSION: u32 = 1;

/// The key of the header in the Parquet key-value metadata.
pub const HEADER_KEY: &str = "replicar";

pub_structs! {
    /// A player of the replay, at its player index.
    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    pub struct PlayerInfo {
        index: u8,
        /// The player's identity across the replay (platform id, else player id, else actor).
        key: String, name: Option<String>,
        /// 0 blue, 1 orange.
        team: u8, body_product_id: Option<u32>,
        /// RocketSim's car body configuration for the player.
        hitbox: String,
        /// The player's match statistics at the end of the replay, as the game counted them (`StatKind` names, and
        /// `score`): every statistic of the header's `counted_stats` (0 when the player's counter was never sent), and
        /// `score` when sent.
        #[serde(default)]
        final_stats: std::collections::BTreeMap<String, i32>,
    }

    /// A boost pad of the arena, at its pad index.
    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    pub struct PadInfo { position: [f32; 3], is_big: bool }

    /// A play segment.
    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    pub struct SegmentInfo {
        first_frame: u32, last_frame: u32,
        /// Future-derived: how it ends (`SegmentEnd::name`).
        end: String,
    }
}

fn frames() -> String {
    "frames".to_owned()
}
fn one() -> u32 {
    1
}

pub_structs! {
    /// The header.
    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    pub struct Header {
        format_version: u32,
        /// The SHA-256 of the replay file, hex.
        replay_sha256: String, replicar_version: String, rocketsim_version: String,
        /// The platform the states were simulated on (`x86_64-windows`, `aarch64-linux`, ...): the platforms' maths
        /// libraries differ in the last bit, so only the same platform resimulates them exactly. Empty when unknown.
        #[serde(default)] platform: String,
        /// The column groups written, the state's precision, and whether frames outside play are included.
        groups: Vec<String>, precision: String, all_frames: bool,
        /// `ticks` (a row per simulated tick in play, every `tick_step`-th) or `frames` (a row per replay frame).
        #[serde(default = "frames")] rows: String,
        #[serde(default = "one")] tick_step: u32,
        players: Vec<PlayerInfo>, pads: Vec<PadInfo>, segments: Vec<SegmentInfo>,
        /// The final scores as the replay's last frame shows them (blue, orange): the match result, which never
        /// reaches a frame.
        final_scores: [Option<i32>; 2],
        /// The match statistics (`StatKind` names) the replay's object table names: the build counts them, and a player
        /// without updates has 0. The others are unknown for every player (absent from `final_stats`, never in
        /// `stat_events`): the build may not count them, or names them only once someone has one.
        #[serde(default)] counted_stats: Vec<String>,
        /// The SHA-256 of every frame's ball and car bodies (position, velocity, angular velocity, rotation as
        /// float32 bits, frame by frame, players in order): a resimulation must reproduce it. Empty when unknown.
        #[serde(default)] state_sha256: String,
        /// The conversion's configuration and what it counted, as the converter reports them.
        configuration: serde_json::Value, diagnostics: serde_json::Value,
    }
}
