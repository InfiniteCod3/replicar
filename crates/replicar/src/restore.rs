//! A RocketSim state restored from a file row (`replicar_format::read_states`). The rotation comes back from
//! a unit quaternion (within 1e-6 per matrix element of the simulated one, RESULTS.md, "v2: the file format"),
//! the wheels only as touching or not (a touching wheel gets placeholder ray-hit fields), and nothing of
//! RocketSim's hidden wheel and contact-solver state: a restored state is a snapshot to inspect or to start a new
//! simulation from, not an exact continuation. For exact states, resimulate (`Converter::resimulate`).
//!
//! Put a restored state into an arena with [`set_arena_state`]. It drops the contact state the arena's own past
//! left behind, places every body, and then refreshes each car's sticky gate. RocketSim keeps that gate from the
//! previous tick on the car, outside `CarState`: `Arena::reset_car_transient_contacts` clears it and
//! `Arena::set_car_state_full` cannot set it, so without the refresh a grounded car gets no sticky force on its
//! first tick and keeps the lost velocity (0.5 * g * dt, 2.7 UU/s on the floor) through the whole rollout.

use glam::{Mat3A, Quat, Vec3A};
use replicar_format::header::Header;
use replicar_format::read_states;
use replicar_format::record::{Body, Car, Controls};
use rocketsim::{
    Arena, ArenaState, BallState, BoostPadConfig, BoostPadState, CarControls, CarInfo, CarState,
    GameMode, PhysState,
};

use crate::Error;
use crate::hitbox::Hitbox;

fn invalid(why: String) -> Error {
    Error::Resimulation(format!("cannot restore the state: {why}"))
}

/// Ticks stepped on a freshly created scratch arena (before adding cars) so active RocketSim
/// extra-hit cooldowns (`<= 24` ticks / `0.2s`) never underflow tick 0 on the first roll.
pub(crate) const EXTRA_HIT_WARMUP_TICKS: u64 = 30;

/// Rebases a scratch arena's `last_extra_hit_tick` from `src_tick` coordinates back into replay
/// `dst_tick` coordinates, preserving the exact age (`src_tick - t`). When `state_hit` is `None`
/// (no hit in the scratch arena and any prior hit predated tick 0 of the scratch arena), keeps
/// `fallback` if it does not exceed `dst_tick`.
#[must_use]
pub(crate) fn rebase_last_extra_hit(
    state_hit: Option<u64>,
    src_tick: u64,
    dst_tick: u64,
    fallback: Option<u64>,
) -> Option<u64> {
    match state_hit {
        Some(t) => src_tick
            .checked_sub(t)
            .and_then(|age| dst_tick.checked_sub(age)),
        None => fallback.filter(|&t| t <= dst_tick),
    }
}

pub(crate) fn phys(body: &Body) -> PhysState {
    PhysState {
        pos: Vec3A::from(body.position),
        rot_mat: Mat3A::from_quat(Quat::from_array(body.rotation).normalize()),
        vel: Vec3A::from(body.velocity),
        ang_vel: Vec3A::from(body.angular_velocity),
    }
}

pub(crate) fn controls(c: &Controls) -> CarControls {
    CarControls {
        throttle: c.throttle,
        steer: c.steer,
        pitch: c.pitch,
        yaw: c.yaw,
        roll: c.roll,
        jump: c.jump,
        boost: c.boost,
        handbrake: c.handbrake,
    }
}

/// A car's state from its row. RocketSim keeps the contact cache private: the ground flag and the touching
/// wheels go in through `set_contact_flags` (a touching wheel gets placeholder ray-hit fields), the previous
/// controls through `set_prev_controls`, and the world-contact normal, which has no setter, through the state's
/// serde form (ROCKETSIM_NOTES.md, "The car's contact cache has no full setter").
pub(crate) fn car_state(car: &Car) -> Result<CarState, Error> {
    let i = &car.internals;
    // Fields the file does not store (`jump_hold_broken`, `bump_cooldown_victim`, and any a later RocketSim
    // release adds) keep their defaults. (A struct literal cannot fill the private cache.)
    let mut state = CarState::DEFAULT;
    state.phys = phys(&car.body);
    state.controls = controls(&car.controls);
    state.has_jumped = i.has_jumped;
    state.has_double_jumped = i.has_double_jumped;
    state.has_flipped = i.has_flipped;
    state.flip_rel_torque = Vec3A::from(i.flip_relative_torque);
    state.jump_ticks = i.jump_ticks;
    state.flip_time = i.flip_time;
    state.is_flipping = i.is_flipping;
    state.is_jumping = i.is_jumping;
    state.air_time = i.air_time;
    state.air_time_since_jump = i.air_time_since_jump;
    state.boost = car.boost;
    state.time_since_boosted = i.time_since_boosted;
    state.is_boosting = i.is_boosting;
    state.boosting_time = i.boosting_time;
    state.is_supersonic = i.is_supersonic;
    state.supersonic_grace_timer = i.supersonic_grace_timer;
    state.handbrake_val = i.handbrake_value;
    state.is_auto_flipping = i.is_auto_flipping;
    state.auto_flip_timer = i.auto_flip_timer;
    state.auto_flip_torque_scale = i.auto_flip_torque_scale;
    state.bump_cooldown_timer = i.bump_cooldown_timer;
    state.last_extra_hit_tick = i.last_extra_hit_tick;
    state.is_demoed = i.is_demoed;
    state.demo_respawn_timer = i.demo_respawn_timer;
    state.set_contact_flags(i.is_on_ground, i.wheels_with_contact);
    state.set_prev_controls(controls(&car.previous_controls));
    match i.world_contact_normal {
        None => Ok(state),
        Some(normal) => with_world_contact_normal(state, Vec3A::from(normal)),
    }
}

/// `state` with the world-contact normal set, through serde (the only way in while the contact cache is private).
fn with_world_contact_normal(state: CarState, normal: Vec3A) -> Result<CarState, Error> {
    let fail = |e: serde_json::Error| invalid(format!("world contact normal: {e}"));
    let mut value = serde_json::to_value(state).map_err(fail)?;
    let cache = value
        .get_mut("cache")
        .and_then(|c| c.get_mut("world_contact_normal"))
        .ok_or_else(|| {
            invalid("RocketSim's car state has no cache.world_contact_normal".to_owned())
        })?;
    *cache = serde_json::to_value(Some(normal)).map_err(fail)?;
    serde_json::from_value(value).map_err(fail)
}

/// The state of one row: its sim tick, the ball, every player with a car (absent players are left out), and
/// the pads of the header's layout.
pub fn arena_state(header: &Header, row: &replicar_format::StateRow) -> Result<ArenaState, Error> {
    let mut state = ArenaState::new_empty(GameMode::Soccar);
    state.tick_count = row.sim_tick;
    let mut ball = BallState::default();
    ball.phys = phys(&row.state.ball.body);
    ball.tick_count_since_kickoff = row.state.ball.ticks_since_kickoff;
    state.ball = ball;
    for (player, car) in header.players.iter().zip(&row.state.cars) {
        let Some(car) = car else {
            continue;
        };
        let hitbox = Hitbox::from_name(&player.hitbox)
            .ok_or_else(|| invalid(format!("unknown hitbox {}", player.hitbox)))?;
        let team = match player.team {
            0 => rocketsim::Team::Blue,
            1 => rocketsim::Team::Orange,
            other => return Err(invalid(format!("team {other}"))),
        };
        state.cars.push((
            CarInfo {
                idx: usize::from(player.index),
                team,
                config: hitbox.config(),
            },
            car_state(car)?,
        ));
    }
    for (pad, cooldown) in header.pads.iter().zip(&row.state.pad_cooldowns) {
        state.boost_pads.push((
            BoostPadConfig {
                pos: Vec3A::from(pad.position),
                is_big: pad.is_big,
            },
            BoostPadState {
                cooldown: *cooldown,
                ..BoostPadState::default()
            },
        ));
    }
    Ok(state)
}

/// Puts `state` (from [`arena_state`]) into `arena`, whose cars must already exist at the state's car indices and
/// whose pads must match the state's. Each car's last extra ball hit keeps its age relative to the arena's own
/// tick count (`None` when that age reaches before the arena's tick 0). The arena's tick count is unchanged.
pub fn set_arena_state(arena: &mut Arena, state: &ArenaState) -> Result<(), Error> {
    if let Some((info, _)) = state
        .cars
        .iter()
        .find(|(info, _)| info.idx >= arena.num_cars())
    {
        return Err(invalid(format!(
            "car {} is not in the arena ({} cars)",
            info.idx,
            arena.num_cars()
        )));
    }
    if state.boost_pads.len() != arena.num_boost_pads() {
        return Err(invalid(format!(
            "{} pads in the state, {} in the arena",
            state.boost_pads.len(),
            arena.num_boost_pads()
        )));
    }
    let now = arena.tick_count();
    arena.clear_persistent_manifolds();
    for (info, car) in &state.cars {
        let mut car = *car;
        car.last_extra_hit_tick = car
            .last_extra_hit_tick
            .and_then(|t| now.checked_sub(state.tick_count.checked_sub(t)?));
        arena.reset_car_transient_contacts(info.idx);
        arena.set_car_state_full(info.idx, car);
    }
    arena.set_ball_state(state.ball);
    for (p, (_, pad)) in state.boost_pads.iter().enumerate() {
        arena.set_boost_pad_state(p, pad.clone());
    }
    // The gate's raycast must see every body at its restored place.
    for (info, _) in &state.cars {
        arena.refresh_car_sticky_gate(info.idx);
    }
    Ok(())
}

/// Every row's restored state from a file with the `state` group.
pub fn arena_states(
    path: &std::path::Path,
) -> Result<Vec<(replicar_format::FrameIndex, ArenaState)>, Error> {
    let (header, rows) = read_states(path)?;
    rows.iter()
        .map(|row| Ok((row.frame, arena_state(&header, row)?)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use rocketsim::{ArenaConfig, DemoMode, Team};

    fn arena(mode: GameMode) -> Arena {
        let mut config = ArenaConfig::new(mode);
        config.mutators.demo_mode = DemoMode::Disabled;
        let mut arena = Arena::new_with_config(config);
        arena.add_car(Team::Blue, Hitbox::Octane.config());
        arena
    }

    fn drive(arena: &mut Arena, steer: f32, ticks: usize) {
        arena.set_car_controls(
            0,
            CarControls {
                throttle: 1.0,
                steer,
                ..CarControls::default()
            },
        );
        for _ in 0..ticks {
            arena.step_tick();
        }
    }

    /// Needs the collision meshes, which are local; skips without them.
    #[test]
    fn a_restored_grounded_car_steps_like_the_continuing_simulation() {
        let meshes =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../collision_meshes");
        if !meshes.join("soccar").is_dir() {
            eprintln!("skipping restore test: local meshes missing");
            return;
        }
        crate::Meshes::load(&meshes).expect("meshes");
        let mut live = arena(GameMode::Soccar);
        drive(&mut live, 0.3, 120);
        assert!(live.get_car_state(0).is_on_ground());
        let snapshot = live.get_arena_state();
        live.step_tick();

        // An arena with a past of its own, as when one arena restores many rows.
        let mut restored = arena(GameMode::Soccar);
        drive(&mut restored, -1.0, 30);
        set_arena_state(&mut restored, &snapshot).expect("restore");
        assert_eq!(restored.get_car_state(0).phys, snapshot.cars[0].1.phys);
        assert_eq!(restored.get_ball_state().phys, snapshot.ball.phys);
        restored.step_tick();

        let error = (restored.get_car_state(0).phys.vel - live.get_car_state(0).phys.vel).length();
        assert!(error < 0.1, "velocity off by {error} UU/s after one tick");
    }

    #[test]
    fn the_last_extra_hit_keeps_its_age_on_the_arena_tick_count() {
        let mut void = arena(GameMode::TheVoid);
        drive(&mut void, 0.0, 10);
        let mut state = void.get_arena_state();
        state.tick_count = 1000;
        for (hit, rebased) in [(Some(995), Some(5)), (Some(980), None), (None, None)] {
            state.cars[0].1.last_extra_hit_tick = hit;
            set_arena_state(&mut void, &state).expect("restore");
            assert_eq!(void.get_car_state(0).last_extra_hit_tick, rebased);
        }
    }

    #[test]
    fn rebase_last_extra_hit_maps_scratch_ticks_back_to_sim_ticks() {
        // New hit during roll at scratch tick 1_636_945 when dst sim_tick is 42_303 (age 0 and age 2).
        assert_eq!(
            rebase_last_extra_hit(Some(1_636_945), 1_636_945, 42_303, None),
            Some(42_303)
        );
        assert_eq!(
            rebase_last_extra_hit(Some(1_636_945), 1_636_947, 42_305, None),
            Some(42_303)
        );
        // Inherited hit from 8 ticks earlier.
        assert_eq!(
            rebase_last_extra_hit(Some(1_636_937), 1_636_945, 42_303, Some(42_295)),
            Some(42_295)
        );
        // Expired hit outside scratch arena's window preserves historical sim_tick fallback.
        assert_eq!(
            rebase_last_extra_hit(None, 40, 42_303, Some(10_000)),
            Some(10_000)
        );
        // Corrupted future fallback is never kept.
        assert_eq!(rebase_last_extra_hit(None, 40, 42_303, Some(99_999)), None);
    }

    #[test]
    fn a_state_that_does_not_fit_the_arena_is_refused() {
        let mut void = arena(GameMode::TheVoid);
        let mut state = void.get_arena_state();
        state.cars[0].0.idx = 1;
        assert!(set_arena_state(&mut void, &state).is_err());
        let mut state = void.get_arena_state();
        state.boost_pads.push((
            BoostPadConfig {
                pos: Vec3A::ZERO,
                is_big: false,
            },
            BoostPadState::default(),
        ));
        assert!(set_arena_state(&mut void, &state).is_err());
    }
}
