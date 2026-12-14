//! Synthetic replays for unit tests: a decoded network feed built directly, without a replay file.

use std::path::{Path, PathBuf};

use glam::{Mat3A, Vec3A};
use replicar_format::FrameIndex;
use rocketsim::{
    Arena, ArenaConfig, ArenaMemWeightMode, BallState, BoostPadConfig, CarBodyConfig, CarState,
    DemoMode, GameMode, Team,
};

use crate::decode::{
    DecodeDiagnostics, GameState, NetworkBody, NetworkFrame, NetworkReplay, NetworkValue,
    ReplayHeader, ValueSource,
};
use crate::hitbox::Hitbox;

/// A value the replay sent at `frame`.
pub(crate) fn sent<T>(value: T, frame: u32) -> NetworkValue<T> {
    NetworkValue {
        value,
        frame: FrameIndex(frame),
        source: ValueSource::Replay,
    }
}

/// An empty frame in play at `time` seconds.
pub(crate) fn frame(index: u32, time: f32, delta: f32) -> NetworkFrame {
    NetworkFrame {
        index: FrameIndex(index),
        time,
        delta,
        ball: None,
        cars: Vec::new(),
        players: Vec::new(),
        team_scores: [None, None],
        seconds_remaining: None,
        overtime: None,
        game_state: Some(sent(GameState::Active, index)),
        events: Vec::new(),
        pad_records: Vec::new(),
    }
}

/// A body updated at `frame` with a position and a linear velocity.
pub(crate) fn moving_body(frame: u32, position: [f32; 3], velocity: [f32; 3]) -> NetworkBody {
    NetworkBody {
        position: Some(sent(position, frame)),
        linear_velocity: Some(sent(velocity, frame)),
        ..NetworkBody::default()
    }
}

/// A soccar replay of the given frames.
pub(crate) fn replay(frames: Vec<NetworkFrame>) -> NetworkReplay {
    NetworkReplay {
        header: ReplayHeader {
            game_type: "TAGame.Replay_Soccar_TA".to_owned(),
            levels: Vec::new(),
            final_scores: [None, None],
            counted_stats: Vec::new(),
        },
        frames,
        diagnostics: DecodeDiagnostics::default(),
    }
}

pub(crate) const ALL_HITBOXES: [Hitbox; 7] = [
    Hitbox::Octane,
    Hitbox::Dominus,
    Hitbox::Plank,
    Hitbox::Breakout,
    Hitbox::Hybrid,
    Hitbox::Merc,
    Hitbox::Psyclops,
];

pub(crate) struct Lcg(pub(crate) u64);

impl Lcg {
    pub(crate) fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 32) as u32
    }

    pub(crate) fn usize(&mut self, upper: usize) -> usize {
        (self.next_u32() as usize) % upper
    }

    pub(crate) fn f32(&mut self, lo: f32, hi: f32) -> f32 {
        let u = (self.next_u32() as f32) / (u32::MAX as f32);
        lo + (hi - lo) * u
    }

    pub(crate) fn bool(&mut self, p: f32) -> bool {
        self.f32(0.0, 1.0) < p
    }
}

pub(crate) fn load_soccar_meshes() -> bool {
    let meshes = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../collision_meshes");
    let alt_meshes = Path::new(r"C:\stainless2\collision_meshes");
    let mesh_dir: PathBuf = if meshes.join("soccar").is_dir() {
        meshes
    } else if alt_meshes.join("soccar").is_dir() {
        alt_meshes.to_path_buf()
    } else {
        eprintln!("skipping test: local Soccar collision meshes missing");
        return false;
    };
    crate::Meshes::load(&mesh_dir).expect("meshes");
    true
}

pub(crate) fn make_arena(
    mode: GameMode,
    body_cfg: CarBodyConfig,
    boost_pads_enabled: bool,
) -> Arena {
    let mut cfg = ArenaConfig::new(mode);
    cfg.mem_weight_mode = ArenaMemWeightMode::Light;
    cfg.mutators.demo_mode = DemoMode::Disabled;
    if !boost_pads_enabled {
        cfg.mutators.boost_pads_enabled = false;
        cfg.custom_boost_pads = Some(vec![BoostPadConfig {
            pos: Vec3A::new(0.0, 0.0, -10_000.0),
            is_big: false,
        }]);
    }
    let mut arena = Arena::new_with_config(cfg);
    arena.add_car(Team::Blue, body_cfg);
    let mut ball = BallState::default();
    ball.phys.pos = Vec3A::new(5200.0, 5600.0, 1800.0);
    arena.set_ball_state(ball);
    arena.sleep_ball();
    arena
}

pub(crate) fn seed_arena_car(arena: &mut Arena, st: CarState, refresh_contacts: bool) {
    arena.clear_persistent_manifolds();
    arena.reset_car_transient_contacts(0);
    arena.seed_car_state(0, st);
    if refresh_contacts {
        arena.refresh_car_contacts(0);
    } else {
        arena.refresh_car_sticky_gate(0);
    }
}

pub(crate) fn basis_from_up_and_fwd(up: Vec3A, fwd_hint: Vec3A) -> Mat3A {
    let up = up.normalize();
    let fwd = (fwd_hint - up * fwd_hint.dot(up)).normalize();
    let right = up.cross(fwd).normalize();
    let fwd = right.cross(up).normalize();
    Mat3A::from_cols(fwd, right, up)
}

pub(crate) fn assert_vec_bits(a: Vec3A, b: Vec3A, label: &str) {
    assert_eq!(
        [a.x.to_bits(), a.y.to_bits(), a.z.to_bits()],
        [b.x.to_bits(), b.y.to_bits(), b.z.to_bits()],
        "{label}: fast={a:?} vs rocketsim={b:?}"
    );
}

pub(crate) fn assert_car_bits(a: &CarState, b: &CarState, tag: &str) {
    assert_vec_bits(a.phys.pos, b.phys.pos, &format!("{tag} pos"));
    assert_vec_bits(a.phys.vel, b.phys.vel, &format!("{tag} vel"));
    assert_vec_bits(a.phys.ang_vel, b.phys.ang_vel, &format!("{tag} ang_vel"));
    assert_vec_bits(
        a.phys.rot_mat.x_axis,
        b.phys.rot_mat.x_axis,
        &format!("{tag} rot.x"),
    );
    assert_vec_bits(
        a.phys.rot_mat.y_axis,
        b.phys.rot_mat.y_axis,
        &format!("{tag} rot.y"),
    );
    assert_vec_bits(
        a.phys.rot_mat.z_axis,
        b.phys.rot_mat.z_axis,
        &format!("{tag} rot.z"),
    );
    assert_eq!(a.is_on_ground(), b.is_on_ground(), "{tag} is_on_ground");
    assert_eq!(
        a.wheels_with_contact().map(|w| w.is_some()),
        b.wheels_with_contact().map(|w| w.is_some()),
        "{tag} wheels_with_contact"
    );
    assert_eq!(a.has_jumped, b.has_jumped, "{tag} has_jumped");
    assert_eq!(
        a.has_double_jumped, b.has_double_jumped,
        "{tag} has_double_jumped"
    );
    assert_eq!(a.has_flipped, b.has_flipped, "{tag} has_flipped");
    assert_vec_bits(
        a.flip_rel_torque,
        b.flip_rel_torque,
        &format!("{tag} flip_rel_torque"),
    );
    assert_eq!(a.jump_ticks, b.jump_ticks, "{tag} jump_ticks");
    assert_eq!(
        a.flip_time.to_bits(),
        b.flip_time.to_bits(),
        "{tag} flip_time"
    );
    assert_eq!(a.is_flipping, b.is_flipping, "{tag} is_flipping");
    assert_eq!(a.is_jumping, b.is_jumping, "{tag} is_jumping");
    assert_eq!(
        a.jump_hold_broken, b.jump_hold_broken,
        "{tag} jump_hold_broken"
    );
    assert_eq!(a.air_time.to_bits(), b.air_time.to_bits(), "{tag} air_time");
    assert_eq!(
        a.air_time_since_jump.to_bits(),
        b.air_time_since_jump.to_bits(),
        "{tag} air_time_since_jump"
    );
    assert_eq!(a.boost.to_bits(), b.boost.to_bits(), "{tag} boost");
    assert_eq!(
        a.handbrake_val.to_bits(),
        b.handbrake_val.to_bits(),
        "{tag} handbrake_val"
    );
    assert_eq!(a.is_supersonic, b.is_supersonic, "{tag} is_supersonic");
    assert_eq!(
        a.supersonic_grace_timer.to_bits(),
        b.supersonic_grace_timer.to_bits(),
        "{tag} supersonic_grace_timer"
    );
    assert_eq!(
        a.time_since_boosted.to_bits(),
        b.time_since_boosted.to_bits(),
        "{tag} time_since_boosted"
    );
    assert_eq!(
        a.boosting_time.to_bits(),
        b.boosting_time.to_bits(),
        "{tag} boosting_time"
    );
    assert_eq!(a.is_boosting, b.is_boosting, "{tag} is_boosting");
    assert_eq!(
        a.is_auto_flipping, b.is_auto_flipping,
        "{tag} is_auto_flipping"
    );
    assert_eq!(
        a.auto_flip_timer.to_bits(),
        b.auto_flip_timer.to_bits(),
        "{tag} auto_flip_timer"
    );
    assert_eq!(
        a.bump_cooldown_timer.to_bits(),
        b.bump_cooldown_timer.to_bits(),
        "{tag} bump_cooldown_timer"
    );
    assert_eq!(a.prev_controls(), b.prev_controls(), "{tag} prev_controls");
}

pub(crate) fn assert_ball_bits(a: &BallState, b: &BallState, tag: &str) {
    assert_vec_bits(a.phys.pos, b.phys.pos, &format!("{tag} ball.pos"));
    assert_vec_bits(a.phys.vel, b.phys.vel, &format!("{tag} ball.vel"));
    assert_vec_bits(
        a.phys.ang_vel,
        b.phys.ang_vel,
        &format!("{tag} ball.ang_vel"),
    );
    assert_vec_bits(
        a.phys.rot_mat.x_axis,
        b.phys.rot_mat.x_axis,
        &format!("{tag} ball.rot.x"),
    );
    assert_vec_bits(
        a.phys.rot_mat.y_axis,
        b.phys.rot_mat.y_axis,
        &format!("{tag} ball.rot.y"),
    );
    assert_vec_bits(
        a.phys.rot_mat.z_axis,
        b.phys.rot_mat.z_axis,
        &format!("{tag} ball.rot.z"),
    );
    assert_eq!(
        a.tick_count_since_kickoff, b.tick_count_since_kickoff,
        "{tag} ball.tick"
    );
    assert_eq!(
        a.activation_state, b.activation_state,
        "{tag} ball.activation_state"
    );
    assert_eq!(
        a.deactivation_time.to_bits(),
        b.deactivation_time.to_bits(),
        "{tag} ball.deactivation_time"
    );
}
