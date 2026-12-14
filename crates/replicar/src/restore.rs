//! A RocketSim state restored from a file row (`replicar_format::read_states`).

use glam::{Mat3A, Quat, Vec3A};
use replicar_format::header::Header;
use replicar_format::read_states;
use replicar_format::record::{Body, Car, Controls};
use rocketsim::{
    Arena, ArenaState, BallState, BoostPadConfig, BoostPadState, CarControls, CarInfo, CarState,
    GameMode, PhysState,
};

use crate::Error;
use crate::decode::NetworkBody;
use crate::hitbox::Hitbox;
use crate::update_ticks::quaternion;

macro_rules! mk {
    (Self => $($f:ident = $v:expr);* $(; ..$r:expr)? $(;)?) => { Self { $($f: $v,)* $(..$r)? } };
    ($($T:ident)::+ => $($f:ident = $v:expr);* $(; ..$r:expr)? $(;)?) => { $($T)::+ { $($f: $v,)* $(..$r)? } };
}
macro_rules! tblk { ($($t:tt)*) => { $($t)* }; }

fn invalid(why: String) -> Error {
    Error::Resimulation(format!("cannot restore the state: {why}"))
}

/// Warmup ticks on a fresh scratch arena so extra-hit cooldowns never underflow tick 0.
pub(crate) const EXTRA_HIT_WARMUP_TICKS: u64 = 30;

/// Rebases `last_extra_hit_tick` from `src_tick` coordinates into replay `dst_tick` coordinates.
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

pub(crate) fn phys(b: &Body) -> PhysState {
    mk!(PhysState => pos = Vec3A::from(b.position);
        rot_mat = Mat3A::from_quat(Quat::from_array(b.rotation).normalize());
        vel = Vec3A::from(b.velocity); ang_vel = Vec3A::from(b.angular_velocity))
}

pub(crate) fn controls(c: &Controls) -> CarControls {
    mk!(CarControls => throttle = c.throttle; steer = c.steer; pitch = c.pitch; yaw = c.yaw;
        roll = c.roll; jump = c.jump; boost = c.boost; handbrake = c.handbrake)
}

/// Restores a RocketSim `BallState` from a network body updated at `frame`.
pub(crate) fn network_ball_state(body: &NetworkBody, frame: usize) -> Option<BallState> {
    ball_impl(body, frame)
}

/// A car's state from its row.
pub(crate) fn car_state(car: &Car) -> Result<CarState, Error> {
    Ok(car_impl(car))
}

/// The state of one row: its sim tick, ball, active cars, and pad cooldowns.
pub fn arena_state(header: &Header, row: &replicar_format::StateRow) -> Result<ArenaState, Error> {
    arena_impl(header, row)
}

/// Puts `state` into `arena`, refreshing each car's sticky gate and rebasing `last_extra_hit_tick`.
pub fn set_arena_state(arena: &mut Arena, state: &ArenaState) -> Result<(), Error> {
    set_impl(arena, state)
}

/// Every row's restored state from a file with the `state` group.
pub fn arena_states(
    path: &std::path::Path,
) -> Result<Vec<(replicar_format::FrameIndex, ArenaState)>, Error> {
    let (header, rows) = read_states(path)?;
    rows.iter()
        .map(|r| Ok((r.frame, arena_state(&header, r)?)))
        .collect()
}

tblk! {
    fn ball_impl(body: &NetworkBody, frame: usize) -> Option<BallState> {
        let at = |f: replicar_format::FrameIndex| f.get() == frame;
        let pos = body.position.as_ref().filter(|v| at(v.frame))?;
        let vel = body.linear_velocity.as_ref().filter(|v| at(v.frame))?;
        let mut st = BallState::default();
        (st.phys.pos, st.phys.vel) = (Vec3A::from(pos.value), Vec3A::from(vel.value));
        if let Some(ang) = body.angular_velocity_raw.as_ref().filter(|v| at(v.frame)) {
            st.phys.ang_vel = Vec3A::from(ang.value) * 0.01;
        }
        if let Some(q) = body.rotation.as_ref().filter(|v| at(v.frame))
            .and_then(|r| quaternion(r.value)) { st.phys.rot_mat = Mat3A::from_quat(q); }
        Some(st)
    }
    fn car_impl(car: &Car) -> CarState {
        let (i, mut s) = (&car.internals, CarState::DEFAULT);
        (s.phys, s.controls, s.flip_rel_torque, s.boost, s.handbrake_val) = (
            phys(&car.body), controls(&car.controls), Vec3A::from(i.flip_relative_torque),
            car.boost, i.handbrake_value,
        );
        macro_rules! cp { ($($f:ident)*) => { $(s.$f = i.$f;)* }; }
        cp!(has_jumped has_double_jumped has_flipped jump_ticks flip_time is_flipping is_jumping
            air_time air_time_since_jump time_since_boosted is_boosting boosting_time is_supersonic
            supersonic_grace_timer is_auto_flipping auto_flip_timer auto_flip_torque_scale
            bump_cooldown_timer last_extra_hit_tick is_demoed demo_respawn_timer);
        s.set_contact_flags(i.is_on_ground, i.wheels_with_contact);
        s.set_prev_controls(controls(&car.previous_controls));
        s.set_world_contact_normal(i.world_contact_normal.map(Vec3A::from));
        s
    }
    fn arena_impl(header: &Header, row: &replicar_format::StateRow) -> Result<ArenaState, Error> {
        let mut st = ArenaState::new_empty(GameMode::Soccar);
        st.tick_count = row.sim_tick;
        (st.ball.phys, st.ball.tick_count_since_kickoff) =
            (phys(&row.state.ball.body), row.state.ball.ticks_since_kickoff);
        for (p, car) in header.players.iter().zip(&row.state.cars) {
            let Some(car) = car else { continue };
            let hb = Hitbox::from_name(&p.hitbox)
                .ok_or_else(|| invalid(format!("unknown hitbox {}", p.hitbox)))?;
            let team = match p.team {
                0 => rocketsim::Team::Blue, 1 => rocketsim::Team::Orange,
                other => return Err(invalid(format!("team {other}"))),
            };
            st.cars.push((
                mk!(CarInfo => idx = usize::from(p.index); team = team; config = hb.config()),
                car_state(car)?,
            ));
        }
        st.boost_pads.extend(header.pads.iter().zip(&row.state.pad_cooldowns).map(|(p, &cd)| (
            mk!(BoostPadConfig => pos = Vec3A::from(p.position); is_big = p.is_big),
            mk!(BoostPadState => cooldown = cd; ..BoostPadState::default()),
        )));
        Ok(st)
    }
    fn set_impl(arena: &mut Arena, state: &ArenaState) -> Result<(), Error> {
        if let Some((info, _)) = state.cars.iter().find(|(info, _)| info.idx >= arena.num_cars()) {
            return Err(invalid(format!(
                "car {} is not in the arena ({} cars)", info.idx, arena.num_cars(),
            )));
        }
        if state.boost_pads.len() != arena.num_boost_pads() {
            return Err(invalid(format!(
                "{} pads in the state, {} in the arena",
                state.boost_pads.len(), arena.num_boost_pads(),
            )));
        }
        let now = arena.tick_count();
        arena.clear_persistent_manifolds();
        for (info, car) in &state.cars {
            let mut c = *car;
            c.last_extra_hit_tick =
                rebase_last_extra_hit(c.last_extra_hit_tick, state.tick_count, now, None);
            arena.reset_car_transient_contacts(info.idx);
            arena.seed_car_state(info.idx, c);
        }
        arena.set_ball_state(state.ball);
        for (p, (_, pad)) in state.boost_pads.iter().enumerate() {
            arena.set_boost_pad_state(p, pad.clone());
        }
        for (info, _) in &state.cars { arena.refresh_car_sticky_gate(info.idx); }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::{load_soccar_meshes, make_arena};

    macro_rules! cases {
        ($f:path; $($($a:expr),+ => $w:expr);+ $(;)?) => { $(assert_eq!($f($($a),+), $w);)+ };
    }

    tblk! {
        fn drive(a: &mut Arena, steer: f32, ticks: usize) {
            let ctl = mk!(CarControls => throttle = 1.0; steer = steer; ..CarControls::default());
            a.set_car_controls(0, ctl);
            for _ in 0..ticks { a.step_tick(); }
        }
        #[test] fn a_restored_grounded_car_steps_like_the_continuing_simulation() {
            if !load_soccar_meshes() { return; }
            let mut live = make_arena(GameMode::Soccar, Hitbox::Octane.config(), true);
            drive(&mut live, 0.3, 120);
            assert!(live.get_car_state(0).is_on_ground());
            let snap = live.get_arena_state();
            live.step_tick();
            let mut rest = make_arena(GameMode::Soccar, Hitbox::Octane.config(), true);
            drive(&mut rest, -1.0, 30);
            set_arena_state(&mut rest, &snap).expect("restore");
            assert_eq!(
                (rest.get_car_state(0).phys, rest.get_ball_state().phys),
                (snap.cars[0].1.phys, snap.ball.phys),
            );
            rest.step_tick();
            let err = (rest.get_car_state(0).phys.vel - live.get_car_state(0).phys.vel).length();
            assert!(err < 0.1, "velocity off by {err} UU/s after one tick");
        }
        #[test] fn the_last_extra_hit_keeps_its_age_on_the_arena_tick_count() {
            let mut void = make_arena(GameMode::TheVoid, Hitbox::Octane.config(), true);
            drive(&mut void, 0.0, 10);
            let mut st = void.get_arena_state();
            st.tick_count = 1000;
            for (hit, reb) in [(Some(995), Some(5)), (Some(980), None), (None, None)] {
                st.cars[0].1.last_extra_hit_tick = hit;
                set_arena_state(&mut void, &st).expect("restore");
                assert_eq!(void.get_car_state(0).last_extra_hit_tick, reb);
            }
        }
        #[test] fn rebase_last_extra_hit_maps_scratch_ticks_back_to_sim_ticks() {
            cases!(rebase_last_extra_hit;
                Some(1_636_945), 1_636_945, 42_303, None => Some(42_303);
                Some(1_636_945), 1_636_947, 42_305, None => Some(42_303);
                Some(1_636_937), 1_636_945, 42_303, Some(42_295) => Some(42_295);
                None, 40, 42_303, Some(10_000) => Some(10_000);
                None, 40, 42_303, Some(99_999) => None;
            );
        }
        #[test] fn a_state_that_does_not_fit_the_arena_is_refused() {
            let mut void = make_arena(GameMode::TheVoid, Hitbox::Octane.config(), true);
            let mut st = void.get_arena_state();
            st.cars[0].0.idx = 1;
            assert!(set_arena_state(&mut void, &st).is_err());
            let mut st = void.get_arena_state();
            let pad = mk!(BoostPadConfig => pos = Vec3A::ZERO; is_big = false);
            st.boost_pads.push((pad, BoostPadState::default()));
            assert!(set_arena_state(&mut void, &st).is_err());
        }
    }
}
