//! Full-scene post-conversion refinement for contact and touch intervals.
//!
//! `refine.rs` refines intervals where a car is alone (`FAR_CAR = 180` UU) in a single-car scratch arena without
//! other cars or ball-touch targets, skipping close car-car interactions, 50/50 challenges, kickoffs, and intervals
//! altered by ball contacts. This pass runs a full-scene RocketSim arena (all active cars and the ball) on those
//! contact and touch neighborhoods:
//! 1. `place_contact_updates`: shortest-path DP moving contact-adjacent car updates by up to `REACH` ticks under
//!    strict Pareto car-accuracy and discrete-flag guards.
//! 2. `place_contact_controls`: full-scene jump/dodge edge timing, independent driving-channel switch timing
//!    (`steer`, `throttle`, `handbrake`, `boost`), and regularized continuous LM optimization of ground
//!    `(steer, throttle)` and airborne `(pitch, yaw, roll)` jointly minimizing car 12D+boost and post-touch ball
//!    state error.

use std::collections::HashMap;

use glam::{Mat3A, Quat, Vec3A};
use replicar_format::record::{Body, Car, Controls, Frame};
use replicar_format::{CarStatus, Team};
use rocketsim::{
    Arena, ArenaConfig, ArenaMemWeightMode, ArenaSnapshot, BallState, BoostPadConfig, CarState,
    DemoMode, GameMode,
};

use crate::hitbox::Hitbox;
use crate::restore;

/// How far a contact-adjacent car update may move (ticks).
const REACH: i64 = 3;
const MOVES: usize = (2 * REACH + 1) as usize;
/// Proximity radius (UU) around another car or the ball that marks an interval as contact-adjacent.
const CONTACT_CAR_RADIUS: f32 = 220.0;
const CONTACT_BALL_RADIUS: f32 = 220.0;
/// Interval length bounds (ticks).
const LONGEST: usize = 40;
const SHORTEST: usize = 2;
/// Consistency threshold (UU) against the converted row at `b - 1` so we never overwrite mid-interval teleports.
const CONSISTENT_POS: f32 = 4.0;
/// Maximum single-tick car displacement (UU) allowed in a non-teleport interval (`40 UU/tick = 4800 UU/s`).
const MAX_TICK_STEP: f32 = 40.0;
/// Minimum joint cost and gain thresholds.
const UPDATE_WORTH: f32 = 1.5;
const UPDATE_PRICE: f32 = 0.25;
const PRESS_REACH: usize = 5;
const PRESS_WORTH: f32 = 1.0;
const CHANGE_REACH: usize = 4;
const BOOST_REACH: usize = 6;
const HANDBRAKE_REACH: usize = 6;
const BOOST_PER_TICK: f32 = 100.0 / 3.0 / 120.0;
const CHANGE_WORTH: f32 = 0.5;
const CHANGE_MOVES: usize = 3;
/// Post-touch ball error weights (100 UU/s ball vel ~= 8 UU, 10 UU ball pos ~= 8 UU, 1 rad/s spin ~= 1 UU).
const BALL_VEL_WEIGHT: f32 = 0.08;
const BALL_POS_WEIGHT: f32 = 0.8;
const BALL_ANG_WEIGHT: f32 = 1.0;
/// Regularized continuous LM settings.
const LM_ITERS: usize = 4;
const LM_FD_STEP: f32 = 0.08;
const LM_GROUND_PRIOR: f32 = 0.6;
const LM_AIR_PRIOR: f32 = 0.5;
const LM_WORTH: f32 = 0.15;
const LM_REL_GAIN_STOP: f64 = 0.02;
const LM_TINY_SQ_STOP: f64 = 0.01;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
pub(crate) struct ContactRefined {
    pub updates_moved: usize,
    pub presses_moved: usize,
    pub changes_moved: usize,
    pub analog_fitted: usize,
}

fn car_at(frames: &[Frame], row: usize, p: usize) -> Option<&Car> {
    frames.get(row)?.state.cars.get(p)?.as_ref()
}

fn body_rot(body: &Body) -> Option<Mat3A> {
    let q = Quat::from_array(body.rotation);
    (q.is_finite() && q.length_squared() > 1e-8).then(|| Mat3A::from_quat(q.normalize()))
}

/// True when car `p` makes no single-tick teleport (e.g. goal explosion / respawn) on intermediate ticks `a+1..b`.
/// Excludes `row == b` because `frames[b]` holds the truth update snap that contact refinement exists to fix.
fn no_teleport(frames: &[Frame], p: usize, a: usize, b: usize) -> bool {
    for row in a + 1..b {
        let (Some(prev), Some(cur)) = (car_at(frames, row - 1, p), car_at(frames, row, p)) else {
            return false;
        };
        if (Vec3A::from(cur.body.position) - Vec3A::from(prev.body.position)).length()
            > MAX_TICK_STEP
        {
            return false;
        }
    }
    true
}

/// Rejects opposite-half-space flip directions so refinement never overwrites a real flip with a phantom one.
fn flip_dir_ok(sim: &CarState, target: &Car) -> bool {
    if !target.internals.is_flipping {
        return true;
    }
    let t = Vec3A::from(target.internals.flip_relative_torque);
    if t.length_squared() <= 1e-6 {
        return true;
    }
    let d = sim.flip_rel_torque.dot(t);
    d.is_finite() && d >= 0.0
}

/// Geodesic rotation error vector (radians, in world frame) taking `target` to `sim`, NaN-safe.
fn rot_err_vec(sim: Mat3A, target: Mat3A) -> Vec3A {
    let r = sim * target.transpose();
    let v = Vec3A::new(
        r.y_axis.z - r.z_axis.y,
        r.z_axis.x - r.x_axis.z,
        r.x_axis.y - r.y_axis.x,
    );
    let sin2 = v.length();
    let trace = r.x_axis.x + r.y_axis.y + r.z_axis.z;
    let cos2 = trace - 1.0;
    if sin2 < 1e-6 {
        return Vec3A::ZERO;
    }
    let angle = sin2.atan2(cos2);
    let out = v * (angle / sin2);
    if out.is_finite() { out } else { Vec3A::ZERO }
}

fn rot_degrees(a: Mat3A, b: Mat3A) -> f32 {
    rot_err_vec(a, b).length().to_degrees()
}

/// Full 12D + boost car error against `target` (never NaN).
fn car_error(state: &CarState, target: &Car) -> f32 {
    let pos = (state.phys.pos - Vec3A::from(target.body.position)).length();
    let vel = (state.phys.vel - Vec3A::from(target.body.velocity)).length();
    let rot = body_rot(&target.body).map_or(0.0, |r| rot_degrees(state.phys.rot_mat, r));
    // Clamp RocketSim's unclamped post-step flip ang_vel to 5.5 rad/s to match capped server truth.
    let sim_ang = {
        let w = state.phys.ang_vel;
        let n = w.length();
        if n > 5.5 { w * (5.5 / n) } else { w }
    };
    let ang = (sim_ang - Vec3A::from(target.body.angular_velocity)).length();
    let boost = (state.boost - target.boost).abs();
    let total = pos + 0.1 * vel + 0.35 * rot + 1.0 * ang + 2.0 * boost;
    if total.is_finite() {
        total
    } else {
        f32::INFINITY
    }
}

/// Linear `(pos + 0.1 * vel)` car error against `target` (never NaN).
fn linear_error(state: &CarState, target: &Car) -> f32 {
    let pos = (state.phys.pos - Vec3A::from(target.body.position)).length();
    let vel = (state.phys.vel - Vec3A::from(target.body.velocity)).length();
    let total = pos + 0.1 * vel;
    if total.is_finite() {
        total
    } else {
        f32::INFINITY
    }
}

/// Ball error at a post-touch ball truth update (never NaN).
fn ball_error(state: &BallState, target: &Body) -> f32 {
    let pos = (state.phys.pos - Vec3A::from(target.position)).length();
    let vel = (state.phys.vel - Vec3A::from(target.velocity)).length();
    let ang = (state.phys.ang_vel - Vec3A::from(target.angular_velocity)).length();
    let total = BALL_POS_WEIGHT * pos + BALL_VEL_WEIGHT * vel + BALL_ANG_WEIGHT * ang;
    if total.is_finite() {
        total
    } else {
        f32::INFINITY
    }
}

/// Ensures candidate controls neither degrade tracked post-touch ball accuracy nor create phantom ball hits
/// when no ball touch target exists inside the interval.
fn ball_guard_ok(
    rbs: &[BallState],
    orig_ball_end: &BallState,
    orig_ball_err: f32,
    bts: &[usize],
    frames: &[Frame],
    a: usize,
    int_len: usize,
) -> bool {
    if bts.is_empty() {
        let Some(end_b) = rbs.get(int_len - 1) else {
            return false;
        };
        let dp = (end_b.phys.pos - orig_ball_end.phys.pos).length();
        let dv = (end_b.phys.vel - orig_ball_end.phys.vel).length();
        dp.is_finite() && dv.is_finite() && dp <= 0.05 && dv <= 0.5
    } else {
        let new_ball: f32 = bts
            .iter()
            .filter(|&&be| be > a && be - a <= rbs.len())
            .map(|&be| ball_error(&rbs[be - a - 1], &frames[be].state.ball.body))
            .sum();
        new_ball.is_finite() && new_ball <= orig_ball_err + 0.05
    }
}

fn jumps(state: &CarState) -> [bool; 3] {
    [state.has_jumped, state.has_flipped, state.has_double_jumped]
}

fn car_jumps(car: &Car) -> [bool; 3] {
    [
        car.internals.has_jumped,
        car.internals.has_flipped,
        car.internals.has_double_jumped,
    ]
}

fn flags(state: &CarState) -> ([bool; 3], bool, bool) {
    (jumps(state), state.is_on_ground(), state.is_jumping)
}

fn car_flags(car: &Car) -> ([bool; 3], bool, bool) {
    (
        car_jumps(car),
        car.internals.is_on_ground,
        car.internals.is_jumping,
    )
}

/// Counts `(takeoffs, landings)` (`true -> false` and `false -> true` transitions) in a ground-flag sequence.
fn ground_transitions(mut iter: impl Iterator<Item = bool>) -> (usize, usize) {
    let Some(mut prev) = iter.next() else {
        return (0, 0);
    };
    let (mut takeoffs, mut landings) = (0usize, 0usize);
    for cur in iter {
        if prev && !cur {
            takeoffs += 1;
        } else if !prev && cur {
            landings += 1;
        }
        prev = cur;
    }
    (takeoffs, landings)
}

fn orig_ground_transitions(
    frames: &[Frame],
    p: usize,
    first_ground: bool,
    lo: usize,
    hi: usize,
) -> (usize, usize) {
    ground_transitions(std::iter::once(first_ground).chain(
        (lo + 1..=hi).filter_map(|r| car_at(frames, r, p).map(|c| c.internals.is_on_ground)),
    ))
}

fn sim_ground_transitions(first_ground: bool, states: &[CarState]) -> (usize, usize) {
    ground_transitions(
        std::iter::once(first_ground).chain(states.iter().map(CarState::is_on_ground)),
    )
}

/// True when `car.boost` does not pick up a pad across `lo..=hi`.
fn no_boost_pickup(frames: &[Frame], p: usize, lo: usize, hi: usize) -> bool {
    let mut prev = match car_at(frames, lo, p) {
        Some(c) => c.boost,
        None => return false,
    };
    for row in lo + 1..=hi {
        let Some(c) = car_at(frames, row, p) else {
            return false;
        };
        if c.boost > prev + 0.25 {
            return false;
        }
        prev = c.boost;
    }
    true
}

/// True when jump/flip flags are cleared in open air (a flip reset) inside `lo..=hi`.
fn has_flip_reset(frames: &[Frame], p: usize, lo: usize, hi: usize) -> bool {
    for row in lo + 1..=hi {
        let (Some(a), Some(b)) = (car_at(frames, row - 1, p), car_at(frames, row, p)) else {
            continue;
        };
        if !a.internals.is_on_ground
            && !b.internals.is_on_ground
            && ((a.internals.has_jumped && !b.internals.has_jumped)
                || (a.internals.has_flipped && !b.internals.has_flipped)
                || (a.internals.has_double_jumped && !b.internals.has_double_jumped))
        {
            return true;
        }
    }
    false
}

fn update_rows(frames: &[Frame], p: usize) -> Vec<usize> {
    (0..frames.len())
        .filter(|&row| {
            frames[row].updates.car_updated.get(p) == Some(&Some(true))
                && car_at(frames, row, p).is_some()
        })
        .collect()
}

fn on_time(frames: &[Frame], p: usize, row: usize) -> bool {
    frames[row].updates.car_ticks_since_update.get(p) != Some(&Some(1))
}

/// All cars active, consecutive ticks, single segment across `[a - margin, b + margin]`.
fn scene_ok(frames: &[Frame], a: usize, b: usize, margin: usize, players: usize) -> bool {
    if a < margin || b + margin >= frames.len() || b - a < SHORTEST || b - a > LONGEST {
        return false;
    }
    let Some(segment) = frames[a].segment else {
        return false;
    };
    (a - margin..=b + margin).all(|row| {
        let fr = &frames[row];
        fr.segment == Some(segment)
            && (row == a - margin || fr.sim_tick == frames[row - 1].sim_tick + 1)
            && fr.state.car_status.len() == players
            && fr.state.cars.len() == players
            && fr.state.car_status.iter().all(|s| *s == CarStatus::Active)
            && fr
                .state
                .cars
                .iter()
                .all(|c| c.as_ref().is_some_and(|c| !c.internals.is_demoed))
    })
}

/// Whether `[a, b]` is a contact/touch neighborhood for car `p` under `car_radius`.
fn is_contact_interval(frames: &[Frame], p: usize, a: usize, b: usize, car_radius: f32) -> bool {
    let lo = a.saturating_sub(REACH as usize);
    let hi = (b + REACH as usize).min(frames.len().saturating_sub(1));
    for row in lo..=hi {
        let fr = &frames[row];
        let Some(car) = car_at(frames, row, p) else {
            continue;
        };
        let pos = Vec3A::from(car.body.position);
        if (Vec3A::from(fr.state.ball.body.position) - pos).length() < CONTACT_BALL_RADIUS {
            return true;
        }
        if fr.state.cars.iter().enumerate().any(|(o, other)| {
            o != p
                && other
                    .as_ref()
                    .is_some_and(|c| (Vec3A::from(c.body.position) - pos).length() < car_radius)
        }) {
            return true;
        }
        if fr
            .game
            .ball_contacts
            .iter()
            .any(|c| c.player == Some(p as u8))
        {
            return true;
        }
    }
    let bc_hi = (b + 6).min(frames.len().saturating_sub(1));
    (a..=bc_hi).any(|row| {
        frames[row]
            .game
            .ball_contacts
            .iter()
            .any(|c| c.player == Some(p as u8))
    })
}

/// Earliest ball-contact row and post-touch ball truth update rows for touches by car `p` occurring within `[a, b]`.
/// Writes target row indices into reusable `out`.
fn ball_targets_into(
    frames: &[Frame],
    p: usize,
    a: usize,
    b: usize,
    out: &mut Vec<usize>,
) -> Option<usize> {
    out.clear();
    let segment = frames[a].segment;
    let tick_a = u64::from(frames[a].replay_tick);
    let tick_b = u64::from(frames[b].replay_tick);
    let scan_hi = (b + 8).min(frames.len().saturating_sub(1));
    let mut earliest_contact: Option<usize> = None;
    for row in a..=scan_hi {
        if frames[row].segment != segment {
            break;
        }
        for bc in &frames[row].game.ball_contacts {
            if bc.player != Some(p as u8) {
                continue;
            }
            if bc.replay_tick + 1 < tick_a || bc.replay_tick > tick_b + 1 {
                continue;
            }
            let contact_row = row.saturating_sub(
                u64::from(frames[row].replay_tick).saturating_sub(bc.from_tick) as usize,
            );
            earliest_contact = Some(earliest_contact.map_or(contact_row, |e| e.min(contact_row)));
            let end_hi = (row + 8).min(frames.len().saturating_sub(1));
            if let Some(b_end) = (row..=end_hi).find(|&j| {
                frames[j].segment == segment
                    && frames[j].updates.ball_ticks_since_update == Some(0)
                    && u64::from(frames[j].replay_tick) >= bc.to_tick
                    && j > a
                    && j <= b + 8
            }) && !out.contains(&b_end)
            {
                out.push(b_end);
            }
        }
    }
    earliest_contact
}

#[inline]
fn controls_bits_eq(a: &Controls, b: &Controls) -> bool {
    a.throttle.to_bits() == b.throttle.to_bits()
        && a.steer.to_bits() == b.steer.to_bits()
        && a.pitch.to_bits() == b.pitch.to_bits()
        && a.yaw.to_bits() == b.yaw.to_bits()
        && a.roll.to_bits() == b.roll.to_bits()
        && a.jump == b.jump
        && a.boost == b.boost
        && a.handbrake == b.handbrake
}

#[inline]
fn first_tape_diff(a: &[Controls], b: &[Controls]) -> usize {
    a.iter()
        .zip(b)
        .position(|(x, y)| !controls_bits_eq(x, y))
        .unwrap_or_else(|| a.len().min(b.len()))
}

#[inline]
fn ensure_snap_slot(snaps: &mut Vec<ArenaSnapshot>, idx: usize) -> &mut ArenaSnapshot {
    if idx >= snaps.len() {
        snaps.resize_with(idx + 1, ArenaSnapshot::new);
    }
    &mut snaps[idx]
}

/// Reusable output buffers for single-car full-scene rollouts.
#[derive(Default)]
struct RollBuf {
    cars: Vec<CarState>,
    ball: Vec<BallState>,
}

/// Cached full-scene start state and per-tick controls for rolling from `from` over `steps` ticks without
/// repeating `restore::car_state` reconstruction or heap allocation on every candidate.
#[derive(Default)]
struct SceneSnapshot {
    cars: Vec<CarState>,
    extra_hit_deltas: Vec<Option<u64>>,
    sim_tick: u64,
    ball: BallState,
    /// Flattened `steps * players` controls array (`step * players + pl`).
    controls: Vec<rocketsim::CarControls>,
    steps: usize,
    active_mask: u16,
}

/// Reusable per-tick `ArenaSnapshot` prefix cache (zero heap allocations after warmup).
#[derive(Default)]
struct ContactPrefixCache {
    /// Arena state immediately before stepping tick `start_step + slot`.
    /// Never cleared so inner `Vec` capacities stay allocated across intervals.
    snaps: Vec<ArenaSnapshot>,
    start_step: usize,
    valid_snaps: usize,
    tape: Vec<Controls>,
    cars: Vec<CarState>,
    ball: Vec<BallState>,
    active_mask: u16,
    steps: usize,
    p: usize,
}

fn fill_scene_snapshot(
    players: usize,
    frames: &[Frame],
    from: usize,
    steps: usize,
    p: usize,
    out: &mut SceneSnapshot,
) -> bool {
    let Some(fr0) = frames.get(from) else {
        return false;
    };
    if from + steps >= frames.len() {
        return false;
    }
    let all_mask: u16 = if players <= 16 {
        ((1u32 << players) - 1) as u16
    } else {
        u16::MAX
    };
    let active_mask = if players <= 16 && players > 1 {
        const BALL_LINK_DIST_SQ: f32 = 650.0 * 650.0;
        const CAR_LINK_DIST_SQ: f32 = 550.0 * 550.0;
        let mut near_ball = [false; 16];
        for r in from..=from + steps {
            let fr = &frames[r];
            let bpos = Vec3A::from(fr.state.ball.body.position);
            for bc in &fr.game.ball_contacts {
                if let Some(pl) = bc.player
                    && (pl as usize) < players
                {
                    near_ball[pl as usize] = true;
                }
            }
            for pl in 0..players {
                if let Some(c) = car_at(frames, r, pl)
                    && Vec3A::from(c.body.position).distance_squared(bpos) < BALL_LINK_DIST_SQ
                {
                    near_ball[pl] = true;
                }
            }
        }
        let mut mask: u16 = 1u16 << p;
        loop {
            let mut added = false;
            let active_ball =
                (0..players).any(|a_pl| (mask & (1u16 << a_pl)) != 0 && near_ball[a_pl]);
            for pl in 0..players {
                if (mask & (1u16 << pl)) != 0 {
                    continue;
                }
                let linked = (active_ball && near_ball[pl])
                    || (from..=from + steps).any(|r| {
                        let Some(co) = car_at(frames, r, pl) else {
                            return false;
                        };
                        let po = Vec3A::from(co.body.position);
                        (0..players).any(|a_pl| {
                            (mask & (1u16 << a_pl)) != 0
                                && car_at(frames, r, a_pl).is_some_and(|ca| {
                                    po.distance_squared(Vec3A::from(ca.body.position))
                                        < CAR_LINK_DIST_SQ
                                })
                        })
                    });
                if linked {
                    mask |= 1u16 << pl;
                    added = true;
                }
            }
            if !added {
                break;
            }
        }
        mask
    } else {
        all_mask
    };

    out.cars.clear();
    out.extra_hit_deltas.clear();
    for pl in 0..players {
        let Some(car) = car_at(frames, from, pl) else {
            return false;
        };
        if players <= 16 && (active_mask & (1u16 << pl)) == 0 {
            out.cars.push(CarState::DEFAULT);
            out.extra_hit_deltas.push(None);
            continue;
        }
        let Ok(state) = restore::car_state(car) else {
            return false;
        };
        let delta = state
            .last_extra_hit_tick
            .and_then(|t| fr0.sim_tick.checked_sub(t));
        out.cars.push(state);
        out.extra_hit_deltas.push(delta);
    }
    out.ball = BallState {
        phys: restore::phys(&fr0.state.ball.body),
        tick_count_since_kickoff: fr0.state.ball.ticks_since_kickoff,
        ..BallState::default()
    };

    out.controls.clear();
    out.controls.reserve(steps * players);
    for step in 0..steps {
        let Some(fr) = frames.get(from + step) else {
            return false;
        };
        for pl in 0..players {
            let Some(car) = fr.state.cars.get(pl).and_then(Option::as_ref) else {
                return false;
            };
            if players <= 16 && (active_mask & (1u16 << pl)) == 0 {
                out.controls.push(rocketsim::CarControls::default());
            } else {
                out.controls.push(restore::controls(&car.controls));
            }
        }
    }
    out.sim_tick = fr0.sim_tick;
    out.steps = steps;
    out.active_mask = active_mask;
    true
}

struct SubsetScratch {
    arena: Arena,
    tick: u64,
    local_to_global: Vec<usize>,
    global_to_local: [u8; 16],
}

impl SubsetScratch {
    fn new(mask: u16, hitboxes: &[Hitbox], teams: &[Team]) -> Self {
        let mut config = ArenaConfig::new(GameMode::Soccar);
        config.mem_weight_mode = ArenaMemWeightMode::Balanced;
        config.mutators.demo_mode = DemoMode::Disabled;
        config.mutators.boost_pads_enabled = false;
        config.custom_boost_pads = Some(vec![BoostPadConfig {
            pos: Vec3A::new(0.0, 0.0, -10_000.0),
            is_big: false,
        }]);
        let mut arena = Arena::new_with_config(config);
        for _ in 0..restore::EXTRA_HIT_WARMUP_TICKS {
            arena.step_tick();
        }
        let mut local_to_global = Vec::new();
        let mut global_to_local = [u8::MAX; 16];
        for (pl, (&hb, &team)) in hitboxes.iter().zip(teams).enumerate() {
            if pl >= 16 || (mask & (1u16 << pl)) == 0 {
                continue;
            }
            let rs_team = match team {
                Team::Blue => rocketsim::Team::Blue,
                Team::Orange => rocketsim::Team::Orange,
            };
            let li = local_to_global.len();
            arena.add_car(rs_team, hb.config());
            local_to_global.push(pl);
            global_to_local[pl] = li as u8;
        }
        Self {
            arena,
            tick: restore::EXTRA_HIT_WARMUP_TICKS,
            local_to_global,
            global_to_local,
        }
    }
}

struct SelectedScratch<'a> {
    arena: &'a mut Arena,
    tick: &'a mut u64,
    l2g: Option<&'a [usize]>,
    g2l: [u8; 16],
    players: usize,
}

impl SelectedScratch<'_> {
    fn seed(&mut self, snap: &SceneSnapshot, p: usize, start_p: Option<(CarState, Option<u64>)>) {
        *self.tick = self.arena.tick_count();
        self.arena.clear_persistent_manifolds();
        if let Some(l2g) = self.l2g {
            for (li, &pl) in l2g.iter().enumerate() {
                let (mut state, delta) = if pl == p
                    && let Some(ov) = start_p
                {
                    ov
                } else {
                    (snap.cars[pl], snap.extra_hit_deltas[pl])
                };
                state.last_extra_hit_tick = delta.and_then(|d| self.tick.checked_sub(d));
                self.arena.reset_car_transient_contacts(li);
                self.arena.seed_car_state(li, state);
            }
            self.arena.set_ball_state(snap.ball);
            for li in 0..l2g.len() {
                self.arena.refresh_car_sticky_gate(li);
            }
        } else {
            for pl in 0..self.players {
                let (mut state, delta) = if pl == p
                    && let Some(ov) = start_p
                {
                    ov
                } else {
                    (snap.cars[pl], snap.extra_hit_deltas[pl])
                };
                state.last_extra_hit_tick = delta.and_then(|d| self.tick.checked_sub(d));
                self.arena.reset_car_transient_contacts(pl);
                self.arena.seed_car_state(pl, state);
            }
            self.arena.set_ball_state(snap.ball);
            for pl in 0..self.players {
                self.arena.refresh_car_sticky_gate(pl);
            }
        }
    }

    #[inline]
    fn restore(&mut self, arena_snap: &ArenaSnapshot) {
        self.arena.restore_snapshot(arena_snap);
        *self.tick = self.arena.tick_count();
    }

    #[allow(clippy::too_many_arguments)]
    fn step_range<const PROBE: bool>(
        &mut self,
        snap: &SceneSnapshot,
        from_step: usize,
        to_step: usize,
        p: usize,
        orig_hit_p: Option<u64>,
        tape_p: Option<&[Controls]>,
        cars_out: &mut Vec<CarState>,
        ball_out: &mut Vec<BallState>,
        mut save_snaps: Option<(&mut Vec<ArenaSnapshot>, usize, usize)>,
    ) {
        let players = self.players;
        if let Some(l2g) = self.l2g {
            let local_p = usize::from(self.g2l[p]);
            for step in from_step..to_step {
                let base = step * players;
                for (li, &pl) in l2g.iter().enumerate() {
                    let ctl = if pl == p
                        && let Some(tape) = tape_p
                    {
                        restore::controls(&tape[step])
                    } else {
                        snap.controls[base + pl]
                    };
                    self.arena.set_car_controls(li, ctl);
                }
                if PROBE {
                    self.arena.step_tick_probe();
                } else {
                    self.arena.step_tick();
                }
                *self.tick += 1;
                let mut st = *self.arena.get_car_state(local_p);
                st.last_extra_hit_tick = restore::rebase_last_extra_hit(
                    st.last_extra_hit_tick,
                    *self.tick,
                    snap.sim_tick + step as u64 + 1,
                    orig_hit_p,
                );
                cars_out.push(st);
                ball_out.push(*self.arena.get_ball_state());
                if let Some((snaps, start_step, save_end)) = save_snaps.as_mut()
                    && step + 1 < *save_end
                {
                    self.arena
                        .save_snapshot(ensure_snap_slot(snaps, step + 1 - *start_step));
                }
            }
        } else {
            for step in from_step..to_step {
                let base = step * players;
                for pl in 0..players {
                    let ctl = if pl == p
                        && let Some(tape) = tape_p
                    {
                        restore::controls(&tape[step])
                    } else {
                        snap.controls[base + pl]
                    };
                    self.arena.set_car_controls(pl, ctl);
                }
                if PROBE {
                    self.arena.step_tick_probe();
                } else {
                    self.arena.step_tick();
                }
                *self.tick += 1;
                let mut st = *self.arena.get_car_state(p);
                st.last_extra_hit_tick = restore::rebase_last_extra_hit(
                    st.last_extra_hit_tick,
                    *self.tick,
                    snap.sim_tick + step as u64 + 1,
                    orig_hit_p,
                );
                cars_out.push(st);
                ball_out.push(*self.arena.get_ball_state());
                if let Some((snaps, start_step, save_end)) = save_snaps.as_mut()
                    && step + 1 < *save_end
                {
                    self.arena
                        .save_snapshot(ensure_snap_slot(snaps, step + 1 - *start_step));
                }
            }
        }
    }
}

fn select_scratch<'a>(
    full_arena: &'a mut Arena,
    full_tick: &'a mut u64,
    subsets: &'a mut HashMap<u16, SubsetScratch>,
    hitboxes: &[Hitbox],
    teams: &[Team],
    players: usize,
    active_mask: u16,
) -> SelectedScratch<'a> {
    let all_mask: u16 = if players <= 16 {
        ((1u32 << players) - 1) as u16
    } else {
        u16::MAX
    };
    if players <= 16 && active_mask != all_mask && active_mask != 0 {
        let sub = subsets
            .entry(active_mask)
            .or_insert_with(|| SubsetScratch::new(active_mask, hitboxes, teams));
        let g2l = sub.global_to_local;
        let l2g: &'a [usize] = &sub.local_to_global;
        SelectedScratch {
            arena: &mut sub.arena,
            tick: &mut sub.tick,
            l2g: Some(l2g),
            g2l,
            players,
        }
    } else {
        SelectedScratch {
            arena: full_arena,
            tick: full_tick,
            l2g: None,
            g2l: [0; 16],
            players,
        }
    }
}

fn roll_from_prefix_cache<const PROBE: bool>(
    sel: &mut SelectedScratch<'_>,
    cache: &ContactPrefixCache,
    snap: &SceneSnapshot,
    steps: usize,
    p: usize,
    tape_p: &[Controls],
    out: &mut RollBuf,
) -> bool {
    if steps > snap.steps || steps > cache.steps || tape_p.len() < steps {
        return false;
    }
    debug_assert_eq!(cache.active_mask, snap.active_mask);
    debug_assert_eq!(cache.p, p);
    out.cars.clear();
    out.ball.clear();
    if steps == 0 {
        return true;
    }
    let raw_diff = first_tape_diff(&cache.tape[..steps], &tape_p[..steps]);
    if raw_diff == steps {
        out.cars.extend_from_slice(&cache.cars[..steps]);
        out.ball.extend_from_slice(&cache.ball[..steps]);
        return true;
    }
    if raw_diff < cache.start_step || cache.valid_snaps == 0 {
        return false;
    }
    let resume_step = raw_diff.min(cache.start_step + cache.valid_snaps - 1);
    out.cars.reserve(steps);
    out.ball.reserve(steps);
    out.cars.extend_from_slice(&cache.cars[..resume_step]);
    out.ball.extend_from_slice(&cache.ball[..resume_step]);
    sel.restore(&cache.snaps[resume_step - cache.start_step]);
    sel.step_range::<PROBE>(
        snap,
        resume_step,
        steps,
        p,
        snap.cars[p].last_extra_hit_tick,
        Some(tape_p),
        &mut out.cars,
        &mut out.ball,
        None,
    );
    true
}

/// Full-scene RocketSim scratch arena with lazy active-car subset arenas and reusable
/// `ArenaSnapshot` prefix caches (`exact_cache` for `step_tick`, `probe_cache` for FD `step_tick_probe`).
struct SceneScratch {
    arena: Arena,
    hitboxes: Vec<Hitbox>,
    teams: Vec<Team>,
    subsets: HashMap<u16, SubsetScratch>,
    players: usize,
    tick: u64,
    exact_cache: ContactPrefixCache,
    probe_cache: ContactPrefixCache,
    tmp_snap: SceneSnapshot,
}

impl SceneScratch {
    fn new(hitboxes: &[Hitbox], teams: &[Team]) -> Self {
        let mut config = ArenaConfig::new(GameMode::Soccar);
        config.mem_weight_mode = ArenaMemWeightMode::Balanced;
        config.mutators.demo_mode = DemoMode::Disabled;
        config.mutators.boost_pads_enabled = false;
        config.custom_boost_pads = Some(vec![BoostPadConfig {
            pos: Vec3A::new(0.0, 0.0, -10_000.0),
            is_big: false,
        }]);
        let mut arena = Arena::new_with_config(config);
        for _ in 0..restore::EXTRA_HIT_WARMUP_TICKS {
            arena.step_tick();
        }
        for (hitbox, team) in hitboxes.iter().zip(teams) {
            let rs_team = match team {
                Team::Blue => rocketsim::Team::Blue,
                Team::Orange => rocketsim::Team::Orange,
            };
            arena.add_car(rs_team, hitbox.config());
        }
        Self {
            arena,
            hitboxes: hitboxes.to_vec(),
            teams: teams.to_vec(),
            subsets: HashMap::new(),
            players: hitboxes.len(),
            tick: restore::EXTRA_HIT_WARMUP_TICKS,
            exact_cache: ContactPrefixCache::default(),
            probe_cache: ContactPrefixCache::default(),
            tmp_snap: SceneSnapshot::default(),
        }
    }

    #[cfg(test)]
    fn roll_snapshot_into(
        &mut self,
        snap: &SceneSnapshot,
        steps: usize,
        p: usize,
        start_p: Option<(CarState, Option<u64>)>,
        tape_p: Option<&[Controls]>,
        out: &mut RollBuf,
    ) -> bool {
        if steps > snap.steps {
            return false;
        }
        if let Some(tape) = tape_p
            && tape.len() < steps
        {
            return false;
        }
        let orig_hit_p = start_p.map_or(snap.cars[p].last_extra_hit_tick, |(c, _)| {
            c.last_extra_hit_tick
        });
        let mut sel = select_scratch(
            &mut self.arena,
            &mut self.tick,
            &mut self.subsets,
            &self.hitboxes,
            &self.teams,
            self.players,
            snap.active_mask,
        );
        sel.seed(snap, p, start_p);
        out.cars.clear();
        out.ball.clear();
        out.cars.reserve(steps);
        out.ball.reserve(steps);
        sel.step_range::<false>(
            snap,
            0,
            steps,
            p,
            orig_hit_p,
            tape_p,
            &mut out.cars,
            &mut out.ball,
            None,
        );
        true
    }

    /// Zero-allocation snapshot + full-scene exact rollout into reusable `out`.
    #[allow(clippy::too_many_arguments)]
    fn roll_into(
        &mut self,
        frames: &[Frame],
        from: usize,
        steps: usize,
        p: usize,
        start_p: Option<&Car>,
        tape_p: Option<&[Controls]>,
        out: &mut RollBuf,
    ) -> bool {
        if !fill_scene_snapshot(self.players, frames, from, steps, p, &mut self.tmp_snap) {
            return false;
        }
        if let Some(tape) = tape_p
            && tape.len() < steps
        {
            return false;
        }
        let Some(fr0) = frames.get(from) else {
            return false;
        };
        let ov = match start_p {
            Some(car) => {
                let Ok(state) = restore::car_state(car) else {
                    return false;
                };
                let delta = state
                    .last_extra_hit_tick
                    .and_then(|t| fr0.sim_tick.checked_sub(t));
                Some((state, delta))
            }
            None => None,
        };
        let orig_hit_p = ov.map_or(self.tmp_snap.cars[p].last_extra_hit_tick, |(c, _)| {
            c.last_extra_hit_tick
        });
        let mut sel = select_scratch(
            &mut self.arena,
            &mut self.tick,
            &mut self.subsets,
            &self.hitboxes,
            &self.teams,
            self.players,
            self.tmp_snap.active_mask,
        );
        sel.seed(&self.tmp_snap, p, ov);
        out.cars.clear();
        out.ball.clear();
        out.cars.reserve(steps);
        out.ball.reserve(steps);
        sel.step_range::<false>(
            &self.tmp_snap,
            0,
            steps,
            p,
            orig_hit_p,
            tape_p,
            &mut out.cars,
            &mut out.ball,
            None,
        );
        true
    }

    /// Seeds the target arena once for `snap`, rolls `tape_p` with exact `step_tick()`, and saves
    /// per-tick `ArenaSnapshot`s for ticks `0..save_snaps_len.clamp(1, steps)` in `exact_cache`.
    fn seed_and_cache_exact(
        &mut self,
        snap: &SceneSnapshot,
        steps: usize,
        save_snaps_len: usize,
        p: usize,
        tape_p: &[Controls],
        out: &mut RollBuf,
    ) -> bool {
        if steps == 0 || steps > snap.steps || tape_p.len() < steps {
            return false;
        }
        let save_end = save_snaps_len.clamp(1, steps);
        let mut sel = select_scratch(
            &mut self.arena,
            &mut self.tick,
            &mut self.subsets,
            &self.hitboxes,
            &self.teams,
            self.players,
            snap.active_mask,
        );
        sel.seed(snap, p, None);
        let ec = &mut self.exact_cache;
        ec.start_step = 0;
        ec.valid_snaps = save_end;
        ec.active_mask = snap.active_mask;
        ec.steps = steps;
        ec.p = p;
        ec.tape.clear();
        ec.tape.extend_from_slice(&tape_p[..steps]);
        ec.cars.clear();
        ec.ball.clear();
        ec.cars.reserve(steps);
        ec.ball.reserve(steps);
        sel.arena.save_snapshot(ensure_snap_slot(&mut ec.snaps, 0));
        sel.step_range::<false>(
            snap,
            0,
            steps,
            p,
            snap.cars[p].last_extra_hit_tick,
            Some(&ec.tape[..steps]),
            &mut ec.cars,
            &mut ec.ball,
            Some((&mut ec.snaps, 0, save_end)),
        );
        out.cars.clear();
        out.ball.clear();
        out.cars.extend_from_slice(&ec.cars);
        out.ball.extend_from_slice(&ec.ball);
        true
    }

    /// Updates `exact_cache` in place for `tape_p` starting from its deepest matching tick snapshot.
    fn sync_exact_cache(
        &mut self,
        snap: &SceneSnapshot,
        steps: usize,
        save_snaps_len: usize,
        p: usize,
        tape_p: &[Controls],
    ) {
        if steps == 0
            || steps > snap.steps
            || tape_p.len() < steps
            || self.exact_cache.valid_snaps == 0
        {
            return;
        }
        debug_assert_eq!(self.exact_cache.steps, steps);
        let save_end = save_snaps_len.clamp(1, steps);
        let raw_diff = first_tape_diff(&self.exact_cache.tape[..steps], &tape_p[..steps]);
        if raw_diff == steps && self.exact_cache.valid_snaps >= save_end {
            return;
        }
        let resume_step = raw_diff.min(self.exact_cache.valid_snaps - 1);
        let mut sel = select_scratch(
            &mut self.arena,
            &mut self.tick,
            &mut self.subsets,
            &self.hitboxes,
            &self.teams,
            self.players,
            snap.active_mask,
        );
        let ec = &mut self.exact_cache;
        ec.tape[raw_diff..steps].copy_from_slice(&tape_p[raw_diff..steps]);
        ec.cars.truncate(resume_step);
        ec.ball.truncate(resume_step);
        sel.restore(&ec.snaps[resume_step]);
        sel.step_range::<false>(
            snap,
            resume_step,
            steps,
            p,
            snap.cars[p].last_extra_hit_tick,
            Some(&ec.tape[..steps]),
            &mut ec.cars,
            &mut ec.ball,
            Some((&mut ec.snaps, 0, save_end)),
        );
        ec.valid_snaps = save_end;
    }

    /// Builds a matching unquantized `step_tick_probe()` baseline and prefix snapshots over
    /// `[min_lo, max_hi)` from `exact_cache.snaps[min_lo]` for unbiased FD Jacobian columns.
    fn build_probe_cache(&mut self, snap: &SceneSnapshot, min_lo: usize, max_hi: usize) {
        let steps = self.exact_cache.steps;
        if steps == 0 || self.exact_cache.valid_snaps == 0 {
            self.probe_cache.valid_snaps = 0;
            return;
        }
        let min_lo = min_lo.min(self.exact_cache.valid_snaps - 1);
        let save_end = max_hi.clamp(min_lo + 1, steps);
        let mut sel = select_scratch(
            &mut self.arena,
            &mut self.tick,
            &mut self.subsets,
            &self.hitboxes,
            &self.teams,
            self.players,
            snap.active_mask,
        );
        let ec = &self.exact_cache;
        let pc = &mut self.probe_cache;
        pc.start_step = min_lo;
        pc.valid_snaps = save_end - min_lo;
        pc.active_mask = ec.active_mask;
        pc.steps = steps;
        pc.p = ec.p;
        pc.tape.clear();
        pc.tape.extend_from_slice(&ec.tape[..steps]);
        pc.cars.clear();
        pc.ball.clear();
        pc.cars.reserve(steps);
        pc.ball.reserve(steps);
        pc.cars.extend_from_slice(&ec.cars[..min_lo]);
        pc.ball.extend_from_slice(&ec.ball[..min_lo]);
        sel.restore(&ec.snaps[min_lo]);
        sel.arena.save_snapshot(ensure_snap_slot(&mut pc.snaps, 0));
        sel.step_range::<true>(
            snap,
            min_lo,
            steps,
            ec.p,
            snap.cars[ec.p].last_extra_hit_tick,
            Some(&pc.tape[..steps]),
            &mut pc.cars,
            &mut pc.ball,
            Some((&mut pc.snaps, min_lo, save_end)),
        );
    }

    /// Exact `step_tick()` rollout resuming from `exact_cache`'s deepest matching tick snapshot.
    fn roll_exact_cached(
        &mut self,
        snap: &SceneSnapshot,
        steps: usize,
        p: usize,
        tape_p: &[Controls],
        out: &mut RollBuf,
    ) -> bool {
        let mut sel = select_scratch(
            &mut self.arena,
            &mut self.tick,
            &mut self.subsets,
            &self.hitboxes,
            &self.teams,
            self.players,
            snap.active_mask,
        );
        roll_from_prefix_cache::<false>(&mut sel, &self.exact_cache, snap, steps, p, tape_p, out)
    }

    /// Unquantized `step_tick_probe()` rollout (LM FD Jacobian columns ONLY), resuming from
    /// `probe_cache`'s deepest matching tick snapshot.
    fn roll_probe_cached(
        &mut self,
        snap: &SceneSnapshot,
        steps: usize,
        p: usize,
        tape_p: &[Controls],
        out: &mut RollBuf,
    ) -> bool {
        let mut sel = select_scratch(
            &mut self.arena,
            &mut self.tick,
            &mut self.subsets,
            &self.hitboxes,
            &self.teams,
            self.players,
            snap.active_mask,
        );
        roll_from_prefix_cache::<true>(&mut sel, &self.probe_cache, snap, steps, p, tape_p, out)
    }
}

/// Runs full-scene contact/touch refinement over `frames` (120 Hz tick rows).
pub(crate) fn refine_contacts(
    frames: &mut [Frame],
    hitboxes: &[Hitbox],
    teams: &[Team],
) -> ContactRefined {
    if hitboxes.is_empty() || hitboxes.len() != teams.len() || frames.len() < 16 {
        return ContactRefined::default();
    }
    let mut scratch = SceneScratch::new(hitboxes, teams);
    let updates_moved = place_contact_updates(frames, &mut scratch);
    let (presses_moved, changes_moved, analog_fitted) =
        place_contact_controls(frames, &mut scratch);
    ContactRefined {
        updates_moved,
        presses_moved,
        changes_moved,
        analog_fitted,
    }
}

/// Full-scene shortest-path DP moving contact-adjacent car updates by up to `REACH` ticks under strict
/// car-accuracy, boost-pickup, and discrete-flag guards.
fn place_contact_updates(frames: &mut [Frame], scratch: &mut SceneScratch) -> usize {
    let players = scratch.players;
    let mut total_moved = 0;
    let mut roll_buf = RollBuf::default();
    for p in 0..players {
        let updates = update_rows(frames, p);
        if updates.len() < 3 {
            continue;
        }
        let n_int = updates.len() - 1;
        let mut eligible = vec![false; n_int];
        let mut contact = vec![false; n_int];
        let mut plain_joint = vec![None::<f32>; n_int];
        let mut plain_car = vec![f32::INFINITY; n_int];
        let mut b_targets: Vec<Vec<usize>> = vec![Vec::new(); n_int];
        let mut earliest_touch: Vec<Option<usize>> = vec![None; n_int];

        for i in 0..n_int {
            let (a, b) = (updates[i], updates[i + 1]);
            if !scene_ok(frames, a, b, REACH as usize, players)
                || has_flip_reset(frames, p, a, b)
                || !no_teleport(frames, p, a, b)
            {
                continue;
            }
            let is_c = is_contact_interval(frames, p, a, b, CONTACT_CAR_RADIUS);
            contact[i] = is_c;
            eligible[i] = true;
            if is_c {
                earliest_touch[i] = ball_targets_into(frames, p, a, b, &mut b_targets[i]);
            }
        }
        let free: Vec<bool> = (0..updates.len())
            .map(|i| {
                i > 0
                    && i + 1 < updates.len()
                    && eligible[i - 1]
                    && eligible[i]
                    && (contact[i - 1] || contact[i])
            })
            .collect();
        if !free.iter().any(|&f| f) {
            continue;
        }

        let mut usable = vec![false; n_int];
        for i in 0..n_int {
            if !eligible[i] || !(free[i] || free[i + 1]) {
                continue;
            }
            let (a, b) = (updates[i], updates[i + 1]);
            let max_end = b_targets[i].iter().copied().max().unwrap_or(b).max(b);
            if !scene_ok(frames, a, max_end.min(frames.len() - 1), 0, players) {
                continue;
            }
            if !scratch.roll_into(frames, a, max_end - a, p, None, None, &mut roll_buf) {
                continue;
            }
            let cs = &roll_buf.cars;
            let bs = &roll_buf.ball;
            let before = &cs[b - a - 2];
            let row = car_at(frames, b - 1, p).expect("scene_ok");
            if (before.phys.pos - Vec3A::from(row.body.position)).length() >= CONSISTENT_POS
                || flags(before) != car_flags(row)
            {
                continue;
            }
            let target = car_at(frames, b, p).expect("scene_ok");
            let ce = car_error(&cs[b - a - 1], target);
            let mut c = ce;
            for &be in &b_targets[i] {
                if be > a && be - a <= bs.len() {
                    c += ball_error(&bs[be - a - 1], &frames[be].state.ball.body);
                }
            }
            if ce.is_finite() && c.is_finite() {
                usable[i] = true;
                plain_car[i] = ce;
                plain_joint[i] = Some(c);
            }
        }
        let free: Vec<bool> = (0..updates.len())
            .map(|i| free[i] && usable[i - 1] && usable[i])
            .collect();

        let mut moves = vec![0i64; updates.len()];
        let mut i = 0;
        while i < updates.len() {
            if !free[i] {
                i += 1;
                continue;
            }
            let first = i;
            while i < updates.len() && free[i] {
                i += 1;
            }
            if !(first..=i).any(|j| plain_joint[j - 1].is_some_and(|c| c > UPDATE_WORTH)) {
                continue;
            }
            let nodes: Vec<usize> = (first - 1..=i).collect();
            let fixed = |n: usize| n == 0 || n == nodes.len() - 1;
            let mut costs = vec![[[f32::INFINITY; MOVES]; MOVES]; nodes.len() - 1];
            let mut car_costs = vec![[[f32::INFINITY; MOVES]; MOVES]; nodes.len() - 1];

            for n in 0..nodes.len() - 1 {
                let idx_int = nodes[n];
                let (a, b) = (updates[nodes[n]], updates[nodes[n + 1]]);
                let start = *car_at(frames, a, p).expect("scene_ok");
                let target = *car_at(frames, b, p).expect("scene_ok");
                let bts = &b_targets[idx_int];
                let et = earliest_touch[idx_int];
                let max_bt = bts.iter().copied().max().unwrap_or(b);
                let car_cap = plain_car[idx_int] + if bts.is_empty() { 0.25 } else { 0.75 };
                for x in 0..MOVES {
                    let dx = x as i64 - REACH;
                    if fixed(n) && dx != 0 {
                        continue;
                    }
                    let from = (a as i64 + dx) as usize;
                    // Never advance `from` onto or past a ball contact/target in this interval (would read
                    // post-touch ball state from `frames[from]` or drop `be <= from`).
                    if dx > 0 && (et.is_some_and(|r| from >= r) || bts.iter().any(|&be| be <= from))
                    {
                        continue;
                    }
                    let longest_end = (b + REACH as usize).max(max_bt);
                    if longest_end >= frames.len() || longest_end <= from {
                        continue;
                    }
                    let mut moved = start;
                    if let Some(there) = car_at(frames, from, p) {
                        // Never paste a ground body onto airborne internals or across a jump/flip boundary.
                        if dx != 0 && car_flags(there) != car_flags(&start) {
                            continue;
                        }
                        moved.internals = there.internals;
                        moved.boost = there.boost;
                    }
                    if !scratch.roll_into(
                        frames,
                        from,
                        longest_end - from,
                        p,
                        Some(&moved),
                        None,
                        &mut roll_buf,
                    ) {
                        continue;
                    }
                    let cs = &roll_buf.cars;
                    let bs = &roll_buf.ball;
                    let mut b_cost = 0.0f32;
                    for &be in bts {
                        if be > from && be - from <= bs.len() {
                            b_cost += ball_error(&bs[be - from - 1], &frames[be].state.ball.body);
                        }
                    }
                    for y in 0..MOVES {
                        let dy = y as i64 - REACH;
                        if fixed(n + 1) && dy != 0 {
                            continue;
                        }
                        let to = (b as i64 + dy) as usize;
                        if to < from + SHORTEST || to - from > cs.len() {
                            continue;
                        }
                        let arrived = &cs[to - from - 1];
                        let there = car_at(frames, to, p).map(car_flags);
                        if (dx != 0 || dy != 0)
                            && (there != Some(flags(arrived)) || !flip_dir_ok(arrived, &target))
                        {
                            continue;
                        }
                        if dx != 0 || dy != 0 {
                            let (orig_to, orig_la) = orig_ground_transitions(
                                frames,
                                p,
                                moved.internals.is_on_ground,
                                from,
                                to,
                            );
                            let (sim_to, sim_la) = sim_ground_transitions(
                                moved.internals.is_on_ground,
                                &cs[..to - from],
                            );
                            if sim_to > orig_to || sim_la > orig_la {
                                continue;
                            }
                        }
                        let ce = car_error(arrived, &target);
                        if (dx != 0 || dy != 0) && ce > car_cap {
                            continue;
                        }
                        let c = ce + b_cost;
                        if ce.is_finite() && c.is_finite() {
                            car_costs[n][x][y] = ce;
                            costs[n][x][y] = c + UPDATE_PRICE * dy.unsigned_abs() as f32;
                        }
                    }
                }
            }
            let zero = REACH as usize;
            let mut best = vec![[f32::INFINITY; MOVES]; nodes.len()];
            let mut back = vec![[zero; MOVES]; nodes.len()];
            best[0][zero] = 0.0;
            for n in 0..nodes.len() - 1 {
                for x in 0..MOVES {
                    if !best[n][x].is_finite() {
                        continue;
                    }
                    for y in 0..MOVES {
                        let total = best[n][x] + costs[n][x][y];
                        if total < best[n + 1][y] {
                            best[n + 1][y] = total;
                            back[n + 1][y] = x;
                        }
                    }
                }
            }
            let last = nodes.len() - 1;
            let as_converted: f32 = (0..last).map(|n| costs[n][zero][zero]).sum();
            let old_car_total: f32 = (0..last).map(|n| car_costs[n][zero][zero]).sum();
            if best[last][zero].is_finite() && best[last][zero] < as_converted - UPDATE_WORTH {
                let mut chain_moves = vec![zero; nodes.len()];
                let mut y = zero;
                for n in (1..=last).rev() {
                    chain_moves[n] = y;
                    y = back[n][y];
                }
                let new_car_total: f32 = (0..last)
                    .map(|n| car_costs[n][chain_moves[n]][chain_moves[n + 1]])
                    .sum();
                // Strict Pareto guard: never trade away chain car accuracy for ball error.
                if new_car_total <= old_car_total + 0.2 {
                    for n in 1..last {
                        moves[nodes[n]] = chain_moves[n] as i64 - REACH;
                    }
                }
            }
        }
        if moves.iter().any(|&m| m != 0) {
            rewrite_contact_moves(frames, p, &updates, &mut moves, scratch, &mut roll_buf);
            total_moved += moves.iter().filter(|&&m| m != 0).count();
        }
    }
    total_moved
}

fn rewrite_contact_moves(
    frames: &mut [Frame],
    p: usize,
    updates: &[usize],
    moves: &mut [i64],
    scratch: &mut SceneScratch,
    roll_buf: &mut RollBuf,
) {
    let cars: Vec<Car> = updates
        .iter()
        .map(|&row| *car_at(frames, row, p).expect("update car"))
        .collect();
    let lates: Vec<u32> = updates
        .iter()
        .map(|&row| u32::from(!on_time(frames, p, row)))
        .collect();
    let ticks: Vec<Option<u32>> = updates
        .iter()
        .map(|&row| {
            frames[row]
                .updates
                .car_update_tick
                .get(p)
                .copied()
                .flatten()
        })
        .collect();

    let mut first = 0;
    while first + 1 < updates.len() {
        if moves[first + 1] == 0 {
            first += 1;
            continue;
        }
        let last = (first + 1..updates.len())
            .find(|&i| moves[i] == 0)
            .unwrap_or(updates.len() - 1);
        let mut rows: Vec<(usize, Car)> = Vec::new();
        let mut start = cars[first];
        let mut whole = moves[last] == 0;
        for i in first..last {
            if !whole {
                break;
            }
            let from = (updates[i] as i64 + moves[i]) as usize;
            let to = (updates[i + 1] as i64 + moves[i + 1]) as usize;
            if to < from + SHORTEST {
                whole = false;
                break;
            }
            if !scratch.roll_into(frames, from, to - from, p, Some(&start), None, roll_buf) {
                whole = false;
                break;
            }
            let cs = &roll_buf.cars;
            let (orig_to, orig_la) =
                orig_ground_transitions(frames, p, start.internals.is_on_ground, from, to);
            let (sim_to, sim_la) =
                sim_ground_transitions(start.internals.is_on_ground, &cs[..to - from]);
            if sim_to > orig_to || sim_la > orig_la {
                whole = false;
                break;
            }
            for (step, state) in cs.iter().enumerate().take(to - from - 1) {
                rows.push((from + step + 1, crate::convert::car(state)));
            }
            let mut second = crate::convert::car(&cs[to - from - 1]);
            second.body = cars[i + 1].body;
            second.boost = cars[i + 1].boost;
            // Verify exact discrete flags and flip direction at EVERY update endpoint along the rewritten chain.
            whole = car_flags(&second) == car_flags(&cars[i + 1])
                && flip_dir_ok(&cs[to - from - 1], &cars[i + 1]);
            rows.push((to, second));
            start = second;
        }
        if whole {
            for (row, new) in rows {
                if let Some(Some(car)) = frames[row].state.cars.get_mut(p) {
                    car.body = new.body;
                    car.internals = new.internals;
                }
            }
        } else {
            for m in &mut moves[first + 1..last] {
                *m = 0;
            }
        }
        first = last;
    }

    let placed_rows: Vec<usize> = (0..updates.len())
        .map(|i| (updates[i] as i64 + moves[i]) as usize)
        .collect();
    let tick_of = |frames: &[Frame], i: usize| {
        if moves[i] == 0 {
            ticks[i]
        } else {
            Some(frames[placed_rows[i]].replay_tick.saturating_sub(lates[i]))
        }
    };
    for i in 0..updates.len() {
        if moves[i] == 0 {
            continue;
        }
        let lo = placed_rows[i].min(updates[i]);
        let hi = if i + 1 < updates.len() {
            placed_rows[i + 1].max(updates[i + 1])
        } else {
            placed_rows[i].max(updates[i]) + 1
        };
        for row in lo..hi {
            // Find the unique latest placed update at or before `row` so rows preceding an earlier
            // moved update (e.g. `moves[i-1]=+3` with `gap=2`) never receive that future update as owner.
            let Some(owner) = owner_for_row(&placed_rows, row) else {
                continue;
            };
            let tick = tick_of(frames, owner);
            if car_at(frames, row, p).is_some() {
                set_update(&mut frames[row], p, tick);
            }
            if let Some(slot) = frames[row].updates.car_updated.get_mut(p)
                && slot.is_some()
            {
                *slot = Some(row == placed_rows[owner]);
            }
        }
    }
}

/// Returns the index `owner` of the latest strictly-increasing `placed[owner] <= row`, or `None` if `row < placed[0]`.
fn owner_for_row(placed: &[usize], row: usize) -> Option<usize> {
    let pos = placed.partition_point(|&r| r <= row);
    pos.checked_sub(1)
}

fn set_update(frame: &mut Frame, p: usize, update_tick: Option<u32>) {
    let since = update_tick.map(|tick| frame.replay_tick.saturating_sub(tick));
    if let Some(slot) = frame.updates.car_update_tick.get_mut(p) {
        *slot = update_tick;
    }
    if let Some(slot) = frame.updates.car_ticks_since_update.get_mut(p) {
        *slot = since;
    }
    if let (Some(slot), Some(since)) = (frame.updates.car_seconds_since_update.get_mut(p), since)
        && slot.is_some()
    {
        *slot = Some(since as f32 / 120.0);
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Edge {
    Air,
    Jump,
}

fn air_press(frames: &[Frame], p: usize, r: usize) -> bool {
    let (Some(before), Some(here), Some(after)) = (
        r.checked_sub(1).and_then(|b| car_at(frames, b, p)),
        car_at(frames, r, p),
        car_at(frames, r + 1, p),
    ) else {
        return false;
    };
    here.controls.jump
        && !before.controls.jump
        && ((after.internals.has_flipped && !here.internals.has_flipped)
            || (after.internals.has_double_jumped && !here.internals.has_double_jumped))
}

fn edges_into(frames: &[Frame], p: usize, a: usize, b: usize, out: &mut Vec<(usize, Edge)>) {
    out.clear();
    for r in a..b {
        if air_press(frames, p, r) {
            out.push((r, Edge::Air));
            continue;
        }
        let Some(prev_r) = r.checked_sub(1) else {
            continue;
        };
        let (Some(before), Some(here), Some(after)) = (
            car_at(frames, prev_r, p),
            car_at(frames, r, p),
            car_at(frames, r + 1, p),
        ) else {
            continue;
        };
        let press = here.controls.jump
            && !before.controls.jump
            && here.internals.is_on_ground
            && !here.internals.is_jumping
            && after.internals.is_jumping;
        let release = !here.controls.jump && before.controls.jump && here.internals.is_jumping;
        if press || release {
            out.push((r, Edge::Jump));
        }
    }
}

fn write_moved_air_press(
    tape: &[Controls],
    int_len: usize,
    at: usize,
    to: usize,
    before: Controls,
    after: Controls,
    out: &mut Vec<Controls>,
) {
    out.clear();
    out.extend_from_slice(tape);
    let released = |mut c: Controls| {
        c.jump = false;
        c
    };
    if to > at {
        let fill = released(if at == 0 { before } else { tape[at - 1] });
        for slot in &mut out[at..to] {
            *slot = fill;
        }
    } else {
        let fill = released(if at + 1 < int_len {
            tape[at + 1]
        } else {
            after
        });
        for slot in &mut out[to + 1..=at] {
            *slot = fill;
        }
        if to > 0 {
            out[to - 1].jump = false;
        }
    }
    out[to] = tape[at];
}

fn write_moved_jump_edge(tape: &[Controls], at: usize, to: usize, out: &mut Vec<Controls>) {
    let after = tape[at].jump;
    out.clear();
    out.extend_from_slice(tape);
    if to > at {
        for slot in &mut out[at..to] {
            slot.jump = !after;
        }
    } else {
        for slot in &mut out[to..at] {
            slot.jump = after;
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Channel {
    Steer,
    Throttle,
    Handbrake,
    Boost,
}

impl Channel {
    fn changed(self, a: &Controls, b: &Controls) -> bool {
        match self {
            Self::Steer => a.steer != b.steer,
            Self::Throttle => a.throttle != b.throttle,
            Self::Handbrake => a.handbrake != b.handbrake,
            Self::Boost => a.boost != b.boost,
        }
    }

    fn copy_from(self, dst: &mut Controls, src: &Controls) {
        match self {
            Self::Steer => dst.steer = src.steer,
            Self::Throttle => dst.throttle = src.throttle,
            Self::Handbrake => dst.handbrake = src.handbrake,
            Self::Boost => dst.boost = src.boost,
        }
    }
}

/// Solves a small symmetric positive-definite system `A x = b` (`dim <= 6`) via Gaussian elimination with
/// partial pivoting; returns `None` if singular or non-finite.
fn solve_small<const N: usize>(
    mut a: [[f64; N]; N],
    mut b: [f64; N],
    dim: usize,
) -> Option<[f64; N]> {
    for col in 0..dim {
        let mut pivot = col;
        let mut best = a[col][col].abs();
        for row in col + 1..dim {
            let v = a[row][col].abs();
            if v > best {
                best = v;
                pivot = row;
            }
        }
        if !best.is_finite() || best < 1e-12 {
            return None;
        }
        if pivot != col {
            a.swap(col, pivot);
            b.swap(col, pivot);
        }
        let diag = a[col][col];
        for row in col + 1..dim {
            let factor = a[row][col] / diag;
            b[row] -= factor * b[col];
            for k in col + 1..dim {
                a[row][k] -= factor * a[col][k];
            }
        }
    }
    let mut x = [0.0f64; N];
    for row in (0..dim).rev() {
        let mut sum = b[row];
        for k in row + 1..dim {
            sum -= a[row][k] * x[k];
        }
        let val = sum / a[row][row];
        if !val.is_finite() {
            return None;
        }
        x[row] = val;
    }
    Some(x)
}

#[derive(Clone, Copy)]
enum AnalogMode {
    Ground,
    Air,
}

/// Writes a modified tape applying `params` (`dim <= 6`) to either ground `(steer, throttle)` or airborne
/// `(pitch, yaw, roll)` over `span_lo..span_hi` while preserving rising jump and dodge press ticks.
#[allow(clippy::too_many_arguments)]
fn apply_analog_into(
    base: &[Controls],
    span_lo: usize,
    span_hi: usize,
    mode: AnalogMode,
    params: &[f32; 6],
    dim: usize,
    prev_jump0: bool,
    out: &mut Vec<Controls>,
) {
    out.clear();
    out.extend_from_slice(base);
    let mid = span_lo + (span_hi.saturating_sub(span_lo)) / 2;
    for step in span_lo..span_hi {
        let c = &mut out[step];
        match mode {
            AnalogMode::Ground => {
                let (ds, dt) = if dim == 4 && step >= mid {
                    (params[1], params[3])
                } else if dim == 4 {
                    (params[0], params[2])
                } else {
                    (params[0], params[1])
                };
                c.steer = (c.steer + ds).clamp(-1.0, 1.0);
                c.throttle = (c.throttle + dt).clamp(-1.0, 1.0);
            }
            AnalogMode::Air => {
                let prev_j = if step == 0 {
                    prev_jump0
                } else {
                    base[step - 1].jump
                };
                // Never perturb a rising jump edge (dodge direction).
                if c.jump && !prev_j {
                    continue;
                }
                let (dp, dy, dr) = if dim == 6 && step >= mid {
                    (params[3], params[4], params[5])
                } else {
                    (params[0], params[1], params[2])
                };
                c.pitch = (c.pitch + dp).clamp(-1.0, 1.0);
                c.yaw = (c.yaw + dy).clamp(-1.0, 1.0);
                c.roll = (c.roll + dr).clamp(-1.0, 1.0);
            }
        }
    }
}

#[cfg(test)]
fn apply_analog(
    base: &[Controls],
    span_lo: usize,
    span_hi: usize,
    mode: AnalogMode,
    params: &[f32; 6],
    dim: usize,
    prev_jump0: bool,
) -> Vec<Controls> {
    let mut out = Vec::with_capacity(base.len());
    apply_analog_into(
        base, span_lo, span_hi, mode, params, dim, prev_jump0, &mut out,
    );
    out
}

fn controls_differ(a: &[Controls], b: &[Controls], lo: usize, hi: usize) -> bool {
    a[lo..hi].iter().zip(&b[lo..hi]).any(|(x, y)| {
        (x.steer - y.steer).abs() > 1e-6
            || (x.throttle - y.throttle).abs() > 1e-6
            || (x.pitch - y.pitch).abs() > 1e-6
            || (x.yaw - y.yaw).abs() > 1e-6
            || (x.roll - y.roll).abs() > 1e-6
    })
}

struct LmCtx<'a> {
    frames: &'a [Frame],
    snap: &'a SceneSnapshot,
    p: usize,
    a: usize,
    int_len: usize,
    span_lo: usize,
    span_hi: usize,
    cancel_lo: usize,
    roll_steps: usize,
    start_ground: bool,
    orig_ground: &'a [bool],
    orig_transitions: (usize, usize),
    target: &'a Car,
    target_rot: Option<Mat3A>,
    end_flags: ([bool; 3], bool, bool),
    bts: &'a [usize],
    orig_ball_end: &'a BallState,
    mode: AnalogMode,
    dim: usize,
    prior_w: f32,
    prev_jump0: bool,
    cancel_rel_y: f32,
    orig_car_err: f32,
    orig_lin_err: f32,
    orig_rot_rad: f32,
    orig_ball_err: f32,
}

fn ground_seq_matches(orig_ground: &[bool], cs: &[CarState]) -> bool {
    cs.len() >= orig_ground.len()
        && orig_ground
            .iter()
            .zip(cs)
            .all(|(&g, s)| s.is_on_ground() == g)
}

/// Reusable scratch buffers for `refine_contact_analog` (zero per-interval heap allocations after warmup).
#[derive(Default)]
struct LmScratch {
    seed_tape: Vec<Controls>,
    cur_tape: Vec<Controls>,
    pert_tape: Vec<Controls>,
    cand_tape: Vec<Controls>,
    broyden_tape: Vec<Controls>,
    cur_buf: RollBuf,
    trial_buf: RollBuf,
    cur_r: Vec<f32>,
    probe_base_r: Vec<f32>,
    trial_r: Vec<f32>,
    jac: Vec<[f64; 6]>,
    broyden_scales: Vec<f64>,
}

#[inline]
fn axis_crossed_clamp(old: f32, new: f32) -> bool {
    (old.abs() >= 1.0 - 1e-6) != (new.abs() >= 1.0 - 1e-6)
}

/// Computes the zero-effect column mask for a Good Broyden rank-1 update after an accepted LM step
/// `params -> cand`. Returns `None` to trigger a fresh FD Jacobian if any control axis crosses
/// `[-1, 1]` saturation or a previously masked column wakes up.
#[allow(clippy::too_many_arguments)]
fn contact_broyden_step_mask(
    ctx: &LmCtx<'_>,
    seed_tape: &[Controls],
    cur_tape: &[Controls],
    cand_tape: &[Controls],
    params: &[f32; 6],
    cand: &[f32; 6],
    zero_phys_mask: u8,
    scratch: &mut Vec<Controls>,
) -> Option<u8> {
    for step in ctx.span_lo..ctx.span_hi {
        let co = &cur_tape[step];
        let cn = &cand_tape[step];
        match ctx.mode {
            AnalogMode::Ground => {
                if axis_crossed_clamp(co.steer, cn.steer)
                    || axis_crossed_clamp(co.throttle, cn.throttle)
                {
                    return None;
                }
            }
            AnalogMode::Air => {
                let prev_j = if step == 0 {
                    ctx.prev_jump0
                } else {
                    seed_tape[step - 1].jump
                };
                if seed_tape[step].jump && !prev_j {
                    continue;
                }
                if axis_crossed_clamp(co.pitch, cn.pitch)
                    || axis_crossed_clamp(co.yaw, cn.yaw)
                    || axis_crossed_clamp(co.roll, cn.roll)
                {
                    return None;
                }
            }
        }
    }
    let mut mask = zero_phys_mask;
    for k in 0..ctx.dim {
        if cand[k].to_bits() == params[k].to_bits() || (mask & (1u8 << k)) != 0 {
            continue;
        }
        let mut p_single = *params;
        p_single[k] = cand[k];
        apply_analog_into(
            seed_tape,
            ctx.span_lo,
            ctx.span_hi,
            ctx.mode,
            &p_single,
            ctx.dim,
            ctx.prev_jump0,
            scratch,
        );
        if !controls_differ(scratch, cur_tape, ctx.span_lo, ctx.span_hi) {
            mask |= 1u8 << k;
        }
    }
    let any_masked_moved =
        (0..ctx.dim).any(|k| (mask & (1u8 << k)) != 0 && cand[k].to_bits() != params[k].to_bits());
    if any_masked_moved {
        let mut p_masked = *cand;
        for k in 0..ctx.dim {
            if (mask & (1u8 << k)) != 0 {
                p_masked[k] = params[k];
            }
        }
        apply_analog_into(
            seed_tape,
            ctx.span_lo,
            ctx.span_hi,
            ctx.mode,
            &p_masked,
            ctx.dim,
            ctx.prev_jump0,
            scratch,
        );
        if controls_differ(scratch, cand_tape, ctx.span_lo, ctx.span_hi) {
            return None;
        }
    }
    Some(mask)
}

/// Safeguarded Good Broyden rank-1 update over the `phys_rows` physics rows of `jac` (leaving the
/// exact linear prior rows `phys_rows..m` untouched). Leaves `jac` unmodified on small step norm
/// or any non-finite value.
#[allow(clippy::too_many_arguments)]
fn contact_broyden_update_physics(
    jac: &mut [[f64; 6]],
    phys_rows: usize,
    dim: usize,
    s: &[f32; 6],
    zero_phys_mask: u8,
    r_old: &[f32],
    r_new: &[f32],
    scales: &mut Vec<f64>,
) -> bool {
    if dim == 0
        || dim > 6
        || phys_rows == 0
        || jac.len() < phys_rows
        || r_old.len() < phys_rows
        || r_new.len() < phys_rows
    {
        return false;
    }
    let mut s_eff = [0.0f64; 6];
    let mut s_norm2 = 0.0f64;
    for k in 0..dim {
        let sk = f64::from(s[k]);
        if !sk.is_finite() {
            return false;
        }
        if (zero_phys_mask & (1u8 << k)) == 0 {
            s_eff[k] = sk;
            s_norm2 += sk * sk;
        }
    }
    if !s_norm2.is_finite() || s_norm2 <= 1e-10 {
        return false;
    }
    let inv_s_norm2 = 1.0 / s_norm2;
    if !inv_s_norm2.is_finite() {
        return false;
    }
    scales.clear();
    scales.reserve(phys_rows);
    for row in 0..phys_rows {
        let ro = f64::from(r_old[row]);
        let rn = f64::from(r_new[row]);
        if !ro.is_finite() || !rn.is_finite() {
            return false;
        }
        let mut js = 0.0f64;
        for (k, &sk) in s_eff[..dim].iter().enumerate() {
            if sk != 0.0 {
                js += jac[row][k] * sk;
            }
        }
        let scale = ((rn - ro) - js) * inv_s_norm2;
        if !scale.is_finite() {
            return false;
        }
        for (k, &sk) in s_eff[..dim].iter().enumerate() {
            if sk != 0.0 && !(jac[row][k] + scale * sk).is_finite() {
                return false;
            }
        }
        scales.push(scale);
    }
    for (row, &scale) in scales.iter().enumerate() {
        for (k, &sk) in s_eff[..dim].iter().enumerate() {
            if sk != 0.0 {
                jac[row][k] += scale * sk;
            }
        }
    }
    true
}

/// Evaluates the full-scene LM residual vector (12 car + 9*ball_targets + `dim` prior) into `out`,
/// balanced across position, velocity, geodesic orientation, angular velocity, and post-touch ball
/// state (pos, vel, spin).
fn lm_residual_into(
    ctx: &LmCtx<'_>,
    cs: &[CarState],
    bs: &[BallState],
    params: &[f32; 6],
    out: &mut Vec<f32>,
) -> bool {
    let Some(end) = cs.get(ctx.int_len - 1) else {
        return false;
    };
    let dp = (end.phys.pos - Vec3A::from(ctx.target.body.position)) * 1.5;
    let dv = (end.phys.vel - Vec3A::from(ctx.target.body.velocity)) * 0.15;
    let dr = ctx
        .target_rot
        .map_or(Vec3A::ZERO, |tr| rot_err_vec(end.phys.rot_mat, tr) * 45.0);
    let sim_ang = {
        let w = end.phys.ang_vel;
        let n = w.length();
        if n > 5.5 { w * (5.5 / n) } else { w }
    };
    let dw = (sim_ang - Vec3A::from(ctx.target.body.angular_velocity)) * 4.0;
    out.clear();
    out.reserve(12 + ctx.bts.len() * 9 + ctx.dim);
    out.extend_from_slice(&[
        dp.x, dp.y, dp.z, dv.x, dv.y, dv.z, dr.x, dr.y, dr.z, dw.x, dw.y, dw.z,
    ]);
    for &be in ctx.bts {
        if be > ctx.a && be - ctx.a <= bs.len() {
            let sb = &bs[be - ctx.a - 1];
            let tb = &ctx.frames[be].state.ball.body;
            let bp = (sb.phys.pos - Vec3A::from(tb.position)) * (BALL_POS_WEIGHT * 1.5);
            let bv = (sb.phys.vel - Vec3A::from(tb.velocity)) * (BALL_VEL_WEIGHT * 1.5);
            let ba = (sb.phys.ang_vel - Vec3A::from(tb.angular_velocity)) * (BALL_ANG_WEIGHT * 1.5);
            out.extend_from_slice(&[bp.x, bp.y, bp.z, bv.x, bv.y, bv.z, ba.x, ba.y, ba.z]);
        }
    }
    for &p in params.iter().take(ctx.dim) {
        out.push(ctx.prior_w * p);
    }
    out.iter().all(|v| v.is_finite())
}

/// Regularized full-scene LM fitting of ground `(steer, throttle)` or airborne `(pitch, yaw, roll)` over
/// `ctx.span_lo..ctx.span_hi`, with active flip-cancel half-space seeding, dead-zone FD sign flip,
/// `step_tick_probe()` finite-difference Jacobians (with matching `probe_base` and prefix snapshots),
/// exact `step_tick()` trial acceptance, and safeguarded Good Broyden rank-1 Jacobian reuse.
///
/// On `Some(new_joint)`, the accepted tape is left in `lm.cand_tape` and exact states in `lm.cur_buf.cars`.
fn refine_contact_analog(
    scratch: &mut SceneScratch,
    ctx: &LmCtx<'_>,
    base_tape: &[Controls],
    cur_joint: f32,
    lm: &mut LmScratch,
) -> Option<f32> {
    if ctx.span_hi <= ctx.span_lo || ctx.span_hi - ctx.span_lo < 2 || ctx.span_hi > ctx.int_len {
        return None;
    }
    let mut params = [0.0f32; 6];
    lm.seed_tape.clear();
    lm.seed_tape.extend_from_slice(base_tape);
    if !scratch.roll_exact_cached(
        ctx.snap,
        ctx.roll_steps,
        ctx.p,
        &lm.seed_tape,
        &mut lm.cur_buf,
    ) {
        return None;
    }
    if !lm_residual_into(
        ctx,
        &lm.cur_buf.cars,
        &lm.cur_buf.ball,
        &params,
        &mut lm.cur_r,
    ) {
        return None;
    }
    let mut cur_sq: f64 = lm.cur_r.iter().map(|&v| f64::from(v) * f64::from(v)).sum();

    // Probe the active flip-cancel half-space only over actively-flipping ticks so pre-flip pitch is preserved.
    if matches!(ctx.mode, AnalogMode::Air)
        && ctx.cancel_rel_y.abs() > 0.01
        && ctx.cancel_lo < ctx.span_hi
    {
        let cancel_sign = ctx.cancel_rel_y.signum();
        for mag in [0.5_f32, 1.0_f32] {
            lm.pert_tape.clear();
            lm.pert_tape.extend_from_slice(base_tape);
            for step in ctx.cancel_lo..ctx.span_hi {
                let prev_j = if step == 0 {
                    ctx.prev_jump0
                } else {
                    base_tape[step - 1].jump
                };
                if lm.pert_tape[step].jump && !prev_j {
                    continue;
                }
                lm.pert_tape[step].pitch = cancel_sign * mag;
            }
            if scratch.roll_exact_cached(
                ctx.snap,
                ctx.roll_steps,
                ctx.p,
                &lm.pert_tape,
                &mut lm.trial_buf,
            ) && flags(&lm.trial_buf.cars[ctx.int_len - 1]) == ctx.end_flags
                && flip_dir_ok(&lm.trial_buf.cars[ctx.int_len - 1], ctx.target)
                && ground_seq_matches(ctx.orig_ground, &lm.trial_buf.cars[..ctx.int_len])
                && ball_guard_ok(
                    &lm.trial_buf.ball,
                    ctx.orig_ball_end,
                    ctx.orig_ball_err,
                    ctx.bts,
                    ctx.frames,
                    ctx.a,
                    ctx.int_len,
                )
                && lm_residual_into(
                    ctx,
                    &lm.trial_buf.cars,
                    &lm.trial_buf.ball,
                    &params,
                    &mut lm.trial_r,
                )
            {
                let sq: f64 = lm
                    .trial_r
                    .iter()
                    .map(|&v| f64::from(v) * f64::from(v))
                    .sum();
                if sq < cur_sq {
                    std::mem::swap(&mut lm.seed_tape, &mut lm.pert_tape);
                    std::mem::swap(&mut lm.cur_buf, &mut lm.trial_buf);
                    std::mem::swap(&mut lm.cur_r, &mut lm.trial_r);
                    cur_sq = sq;
                }
            }
        }
    }

    apply_analog_into(
        &lm.seed_tape,
        ctx.span_lo,
        ctx.span_hi,
        ctx.mode,
        &params,
        ctx.dim,
        ctx.prev_jump0,
        &mut lm.cur_tape,
    );

    let mut lambda = 0.5f64;
    let iters = if ctx.bts.is_empty() {
        LM_ITERS
    } else {
        LM_ITERS + 2
    };
    let max_broyden_refreshes = if ctx.bts.is_empty() { 1 } else { 2 };
    let mut jac_valid = false;
    let mut jac_is_broyden = false;
    let mut broyden_refreshes = 0usize;
    let mut zero_phys_mask = 0u8;

    if cur_sq >= LM_TINY_SQ_STOP {
        for iter in 0..iters {
            let m = lm.cur_r.len();
            let phys_rows = m.saturating_sub(ctx.dim);
            if !jac_valid {
                scratch.sync_exact_cache(
                    ctx.snap,
                    ctx.roll_steps,
                    ctx.int_len,
                    ctx.p,
                    &lm.cur_tape,
                );
                lm.jac.resize(m, [0.0f64; 6]);
                // 0 = lazy uninitialized, 1 = `step_tick_probe()` ready, 2 = exact `step_tick()` fallback.
                let mut probe_mode: u8 = if ctx.dim >= 2 { 0 } else { 2 };
                zero_phys_mask = 0;
                for k in 0..ctx.dim {
                    for row in 0..m {
                        lm.jac[row][k] = 0.0;
                    }
                    // Try inward FD step; if base controls are saturated or in a dead flip half-space, flip sign.
                    let mut h = if params[k] > 0.5 {
                        -LM_FD_STEP
                    } else {
                        LM_FD_STEP
                    };
                    let mut tried_flip = false;
                    let col_sq = loop {
                        let mut p_pert = params;
                        p_pert[k] = (p_pert[k] + h).clamp(-2.0, 2.0);
                        let dh = p_pert[k] - params[k];
                        apply_analog_into(
                            &lm.seed_tape,
                            ctx.span_lo,
                            ctx.span_hi,
                            ctx.mode,
                            &p_pert,
                            ctx.dim,
                            ctx.prev_jump0,
                            &mut lm.pert_tape,
                        );
                        let mut col_sq = 0.0f64;
                        if dh.abs() >= 1e-4
                            && controls_differ(
                                &lm.pert_tape,
                                &lm.cur_tape,
                                ctx.span_lo,
                                ctx.span_hi,
                            )
                        {
                            if probe_mode == 0 {
                                if k + 1 >= ctx.dim {
                                    probe_mode = 2;
                                } else {
                                    scratch.build_probe_cache(ctx.snap, ctx.span_lo, ctx.span_hi);
                                    if lm_residual_into(
                                        ctx,
                                        &scratch.probe_cache.cars,
                                        &scratch.probe_cache.ball,
                                        &params,
                                        &mut lm.probe_base_r,
                                    ) && lm.probe_base_r.len() == m
                                    {
                                        probe_mode = 1;
                                    } else {
                                        probe_mode = 2;
                                    }
                                }
                            }
                            let rolled = if probe_mode == 1 {
                                scratch.roll_probe_cached(
                                    ctx.snap,
                                    ctx.roll_steps,
                                    ctx.p,
                                    &lm.pert_tape,
                                    &mut lm.trial_buf,
                                )
                            } else {
                                scratch.roll_exact_cached(
                                    ctx.snap,
                                    ctx.roll_steps,
                                    ctx.p,
                                    &lm.pert_tape,
                                    &mut lm.trial_buf,
                                )
                            };
                            if rolled
                                && lm_residual_into(
                                    ctx,
                                    &lm.trial_buf.cars,
                                    &lm.trial_buf.ball,
                                    &p_pert,
                                    &mut lm.trial_r,
                                )
                            {
                                let base_r: &[f32] = if probe_mode == 1 {
                                    &lm.probe_base_r
                                } else {
                                    &lm.cur_r
                                };
                                for row in 0..m {
                                    let g =
                                        f64::from(lm.trial_r[row] - base_r[row]) / f64::from(dh);
                                    lm.jac[row][k] = g;
                                    if row < phys_rows {
                                        col_sq += g * g;
                                    }
                                }
                            }
                        }
                        if col_sq > 1e-8 || tried_flip {
                            break col_sq;
                        }
                        tried_flip = true;
                        h = -h;
                    };
                    if col_sq <= 1e-8 {
                        zero_phys_mask |= 1u8 << k;
                    }
                }
                jac_valid = true;
                jac_is_broyden = false;
            }
            let mut jt_j = [[0.0f64; 6]; 6];
            let mut jt_r = [0.0f64; 6];
            for row in 0..m {
                let rv = f64::from(lm.cur_r[row]);
                for i in 0..ctx.dim {
                    let ji = lm.jac[row][i];
                    jt_r[i] -= ji * rv;
                    for j in 0..ctx.dim {
                        jt_j[i][j] += ji * lm.jac[row][j];
                    }
                }
            }
            for i in 0..ctx.dim {
                jt_j[i][i] += lambda * jt_j[i][i].max(1.0);
            }
            let Some(step) = solve_small(jt_j, jt_r, ctx.dim) else {
                if jac_is_broyden && broyden_refreshes < max_broyden_refreshes {
                    jac_valid = false;
                    jac_is_broyden = false;
                    broyden_refreshes += 1;
                    continue;
                }
                if jac_is_broyden {
                    jac_valid = false;
                    jac_is_broyden = false;
                }
                lambda *= 4.0;
                if lambda > 1e4 {
                    break;
                }
                continue;
            };
            let mut cand = params;
            let mut step_sq = 0.0f64;
            for i in 0..ctx.dim {
                let delta = (step[i] as f32).clamp(-0.6, 0.6);
                cand[i] = (cand[i] + delta).clamp(-2.0, 2.0);
                step_sq += f64::from(delta) * f64::from(delta);
            }
            if step_sq < 1e-6 {
                if jac_is_broyden && broyden_refreshes < max_broyden_refreshes {
                    jac_valid = false;
                    jac_is_broyden = false;
                    broyden_refreshes += 1;
                    continue;
                }
                break;
            }
            apply_analog_into(
                &lm.seed_tape,
                ctx.span_lo,
                ctx.span_hi,
                ctx.mode,
                &cand,
                ctx.dim,
                ctx.prev_jump0,
                &mut lm.cand_tape,
            );
            let trial_ok = scratch.roll_exact_cached(
                ctx.snap,
                ctx.roll_steps,
                ctx.p,
                &lm.cand_tape,
                &mut lm.trial_buf,
            ) && flags(&lm.trial_buf.cars[ctx.int_len - 1]) == ctx.end_flags
                && flip_dir_ok(&lm.trial_buf.cars[ctx.int_len - 1], ctx.target)
                && ground_seq_matches(ctx.orig_ground, &lm.trial_buf.cars[..ctx.int_len])
                && ball_guard_ok(
                    &lm.trial_buf.ball,
                    ctx.orig_ball_end,
                    ctx.orig_ball_err,
                    ctx.bts,
                    ctx.frames,
                    ctx.a,
                    ctx.int_len,
                )
                && lm_residual_into(
                    ctx,
                    &lm.trial_buf.cars,
                    &lm.trial_buf.ball,
                    &cand,
                    &mut lm.trial_r,
                );
            let cand_sq: f64 = if trial_ok {
                lm.trial_r
                    .iter()
                    .map(|&v| f64::from(v) * f64::from(v))
                    .sum()
            } else {
                f64::INFINITY
            };
            if cand_sq < cur_sq {
                let actual_red = cur_sq - cand_sq;
                let rel_gain = actual_red / cur_sq.max(1e-12);
                let refresh_broyden_tiny = jac_is_broyden
                    && !ctx.bts.is_empty()
                    && rel_gain < LM_REL_GAIN_STOP
                    && cand_sq >= LM_TINY_SQ_STOP
                    && step_sq >= 1e-4
                    && broyden_refreshes < max_broyden_refreshes
                    && iter + 1 < iters;
                let stop_after = step_sq < 1e-4
                    || cand_sq < LM_TINY_SQ_STOP
                    || (rel_gain < LM_REL_GAIN_STOP && !refresh_broyden_tiny);
                if refresh_broyden_tiny {
                    jac_valid = false;
                    jac_is_broyden = false;
                    broyden_refreshes += 1;
                } else if iter + 1 < iters && !stop_after {
                    let mut actual_step = [0.0f32; 6];
                    for k in 0..ctx.dim {
                        actual_step[k] = cand[k] - params[k];
                    }
                    let mut pred_red = 0.0f64;
                    for row in 0..m {
                        let rv = f64::from(lm.cur_r[row]);
                        let mut js = 0.0f64;
                        for k in 0..ctx.dim {
                            js += lm.jac[row][k] * f64::from(actual_step[k]);
                        }
                        pred_red += rv * rv - (rv + js) * (rv + js);
                    }
                    let rho = if pred_red.is_finite() && pred_red > 1e-9 {
                        actual_red / pred_red
                    } else {
                        0.0
                    };
                    if rho > 0.25
                        && let Some(step_mask) = contact_broyden_step_mask(
                            ctx,
                            &lm.seed_tape,
                            &lm.cur_tape,
                            &lm.cand_tape,
                            &params,
                            &cand,
                            zero_phys_mask,
                            &mut lm.broyden_tape,
                        )
                        && contact_broyden_update_physics(
                            &mut lm.jac,
                            phys_rows,
                            ctx.dim,
                            &actual_step,
                            step_mask,
                            &lm.cur_r,
                            &lm.trial_r,
                            &mut lm.broyden_scales,
                        )
                    {
                        jac_valid = true;
                        jac_is_broyden = true;
                    } else {
                        jac_valid = false;
                        jac_is_broyden = false;
                    }
                } else {
                    jac_valid = false;
                    jac_is_broyden = false;
                }
                params = cand;
                std::mem::swap(&mut lm.cur_buf, &mut lm.trial_buf);
                std::mem::swap(&mut lm.cur_r, &mut lm.trial_r);
                std::mem::swap(&mut lm.cur_tape, &mut lm.cand_tape);
                cur_sq = cand_sq;
                lambda = (lambda * 0.4).max(1e-3);
                if stop_after {
                    break;
                }
            } else if jac_is_broyden && broyden_refreshes < max_broyden_refreshes {
                jac_valid = false;
                jac_is_broyden = false;
                broyden_refreshes += 1;
            } else {
                if jac_is_broyden {
                    jac_valid = false;
                    jac_is_broyden = false;
                }
                lambda *= 4.0;
                if lambda > 1e4 {
                    break;
                }
            }
        }
    }

    apply_analog_into(
        &lm.seed_tape,
        ctx.span_lo,
        ctx.span_hi,
        ctx.mode,
        &params,
        ctx.dim,
        ctx.prev_jump0,
        &mut lm.cand_tape,
    );
    let end = &lm.cur_buf.cars[ctx.int_len - 1];
    let new_car = car_error(end, ctx.target);
    let new_lin = linear_error(end, ctx.target);
    let new_rot = ctx
        .target_rot
        .map_or(0.0, |tr| rot_err_vec(end.phys.rot_mat, tr).length());
    let mut new_ball = 0.0f32;
    for &be in ctx.bts {
        if be > ctx.a && be - ctx.a <= lm.cur_buf.ball.len() {
            new_ball += ball_error(
                &lm.cur_buf.ball[be - ctx.a - 1],
                &ctx.frames[be].state.ball.body,
            );
        }
    }
    let new_joint = new_car + new_ball;
    let (sim_to, sim_la) =
        sim_ground_transitions(ctx.start_ground, &lm.cur_buf.cars[..ctx.int_len]);
    let lin_slack = if ctx.bts.is_empty() { 0.05 } else { 0.20 };
    let rot_slack = if ctx.bts.is_empty() { 0.01 } else { 0.03 };
    if new_car.is_finite()
        && new_lin.is_finite()
        && new_rot.is_finite()
        && new_ball.is_finite()
        && new_joint.is_finite()
        && flags(end) == ctx.end_flags
        && flip_dir_ok(end, ctx.target)
        && (sim_to, sim_la) == ctx.orig_transitions
        && ground_seq_matches(ctx.orig_ground, &lm.cur_buf.cars[..ctx.int_len])
        && ball_guard_ok(
            &lm.cur_buf.ball,
            ctx.orig_ball_end,
            ctx.orig_ball_err,
            ctx.bts,
            ctx.frames,
            ctx.a,
            ctx.int_len,
        )
        && new_car <= ctx.orig_car_err + 0.05
        && new_lin <= ctx.orig_lin_err + lin_slack
        && new_rot <= ctx.orig_rot_rad + rot_slack
        && new_joint < cur_joint - LM_WORTH
    {
        Some(new_joint)
    } else {
        None
    }
}

/// Full-scene jump/dodge edge timing, independent driving-channel switches (plus boost-feather pulses), and
/// continuous 12D LM across ground, air, post-dodge/djump, landing, and takeoff contact/touch intervals.
fn place_contact_controls(
    frames: &mut [Frame],
    scratch: &mut SceneScratch,
) -> (usize, usize, usize) {
    let players = scratch.players;
    let mut presses_moved = 0;
    let mut changes_moved = 0;
    let mut analog_fitted = 0;

    let mut snap = SceneSnapshot::default();
    let mut bts: Vec<usize> = Vec::with_capacity(4);
    let mut tape: Vec<Controls> = Vec::with_capacity(LONGEST + 8);
    let mut tried_tape: Vec<Controls> = Vec::with_capacity(LONGEST + 8);
    let mut best_tape: Vec<Controls> = Vec::with_capacity(LONGEST + 8);
    let mut best_cs: Vec<CarState> = Vec::with_capacity(LONGEST + 8);
    let mut base_buf = RollBuf {
        cars: Vec::with_capacity(LONGEST + 8),
        ball: Vec::with_capacity(LONGEST + 8),
    };
    let mut trial_buf = RollBuf {
        cars: Vec::with_capacity(LONGEST + 8),
        ball: Vec::with_capacity(LONGEST + 8),
    };
    let mut found_edges: Vec<(usize, Edge)> = Vec::with_capacity(8);
    let mut places: Vec<usize> = Vec::with_capacity(8);
    let mut step2_ground: Vec<bool> = Vec::with_capacity(LONGEST);
    let mut orig_ground: Vec<bool> = Vec::with_capacity(LONGEST);
    let mut lm_scratch = LmScratch::default();

    for p in 0..players {
        let updates = update_rows(frames, p);
        for pair in updates.windows(2) {
            let (a, b) = (pair[0], pair[1]);
            if !is_contact_interval(frames, p, a, b, CONTACT_CAR_RADIUS) {
                continue;
            }
            if !scene_ok(frames, a, b, 1, players)
                || has_flip_reset(frames, p, a, b)
                || !no_teleport(frames, p, a, b)
            {
                continue;
            }
            let _ = ball_targets_into(frames, p, a, b, &mut bts);
            let max_end = bts.iter().copied().max().unwrap_or(b).max(b);
            if !scene_ok(frames, a, max_end, 0, players) {
                continue;
            }
            let int_len = b - a;
            let roll_steps = max_end - a;
            let start = *car_at(frames, a, p).expect("scene_ok");
            let target = *car_at(frames, b, p).expect("scene_ok");
            let boost_ok = no_boost_pickup(frames, p, a, b);
            let orig_transitions =
                orig_ground_transitions(frames, p, start.internals.is_on_ground, a, b);
            if !fill_scene_snapshot(players, frames, a, roll_steps, p, &mut snap) {
                continue;
            }
            tape.clear();
            for r in a..max_end {
                tape.push(car_at(frames, r, p).expect("scene_ok").controls);
            }
            if !scratch.seed_and_cache_exact(&snap, roll_steps, int_len, p, &tape, &mut base_buf) {
                continue;
            }
            let before_row = car_at(frames, b - 1, p).expect("scene_ok");
            let consist_err = (base_buf.cars[int_len - 2].phys.pos
                - Vec3A::from(before_row.body.position))
            .length();
            if consist_err >= CONSISTENT_POS
                || flags(&base_buf.cars[int_len - 2]) != car_flags(before_row)
            {
                continue;
            }
            let end_flags = flags(&base_buf.cars[int_len - 1]);
            if end_flags != car_flags(&target) || !flip_dir_ok(&base_buf.cars[int_len - 1], &target)
            {
                continue;
            }
            let joint_cost = |cs: &[CarState], bs: &[BallState]| -> f32 {
                let mut c = car_error(&cs[int_len - 1], &target);
                for &be in &bts {
                    if be > a && be - a <= bs.len() {
                        c += ball_error(&bs[be - a - 1], &frames[be].state.ball.body);
                    }
                }
                c
            };
            let target_rot = body_rot(&target.body);
            let orig_car_err = car_error(&base_buf.cars[int_len - 1], &target);
            let orig_lin_err = linear_error(&base_buf.cars[int_len - 1], &target);
            let orig_rot_rad = target_rot.map_or(0.0, |tr| {
                rot_err_vec(base_buf.cars[int_len - 1].phys.rot_mat, tr).length()
            });
            let mut orig_ball_err = 0.0f32;
            for &be in &bts {
                if be > a && be - a <= base_buf.ball.len() {
                    orig_ball_err +=
                        ball_error(&base_buf.ball[be - a - 1], &frames[be].state.ball.body);
                }
            }
            let orig_ball_end = base_buf.ball[int_len - 1];
            let orig_boost_err = (base_buf.cars[int_len - 1].boost - target.boost).abs();
            let mut best_cost = joint_cost(&base_buf.cars, &base_buf.ball);
            if !orig_car_err.is_finite()
                || !orig_lin_err.is_finite()
                || !orig_ball_err.is_finite()
                || !best_cost.is_finite()
                || best_cost < LM_WORTH
            {
                continue;
            }
            let mut modified = false;

            // 1. Jump/dodge edge timing inside [a, b].
            edges_into(frames, p, a, b, &mut found_edges);
            if !found_edges.is_empty() && best_cost >= PRESS_WORTH {
                let before = car_at(frames, a - 1, p).expect("scene_ok").controls;
                places.clear();
                for &(r, _) in &found_edges {
                    places.push(r - a);
                }
                for (k, &(_, edge)) in found_edges.iter().enumerate() {
                    let at = places[k];
                    let lo = if k == 0 { 0 } else { places[k - 1] + 1 }
                        .max(at.saturating_sub(PRESS_REACH));
                    let hi = if k + 1 == places.len() {
                        int_len
                    } else {
                        places[k + 1]
                    }
                    .min(at + PRESS_REACH + 1);
                    let mut best_meta: Option<(usize, f32)> = None;
                    let mut threshold = best_cost - PRESS_WORTH;
                    for to in lo..hi {
                        if to == at {
                            continue;
                        }
                        match edge {
                            Edge::Air => write_moved_air_press(
                                &tape,
                                int_len,
                                at,
                                to,
                                before,
                                target.controls,
                                &mut tried_tape,
                            ),
                            Edge::Jump => write_moved_jump_edge(&tape, at, to, &mut tried_tape),
                        }
                        if !scratch.roll_exact_cached(
                            &snap,
                            roll_steps,
                            p,
                            &tried_tape,
                            &mut trial_buf,
                        ) {
                            continue;
                        }
                        if flags(&trial_buf.cars[int_len - 1]) != end_flags
                            || !flip_dir_ok(&trial_buf.cars[int_len - 1], &target)
                        {
                            continue;
                        }
                        let (sim_to, sim_la) = sim_ground_transitions(
                            start.internals.is_on_ground,
                            &trial_buf.cars[..int_len],
                        );
                        if (sim_to, sim_la) != orig_transitions
                            || !ball_guard_ok(
                                &trial_buf.ball,
                                &orig_ball_end,
                                orig_ball_err,
                                &bts,
                                frames,
                                a,
                                int_len,
                            )
                        {
                            continue;
                        }
                        let new_car = car_error(&trial_buf.cars[int_len - 1], &target);
                        if new_car > orig_car_err + 0.15 {
                            continue;
                        }
                        let raw = joint_cost(&trial_buf.cars, &trial_buf.ball);
                        let cost = raw + UPDATE_PRICE * to.abs_diff(at) as f32;
                        if cost.is_finite() && cost < threshold {
                            threshold = cost;
                            best_meta = Some((to, raw));
                            best_tape.clear();
                            best_tape.extend_from_slice(&tried_tape);
                            best_cs.clear();
                            best_cs.extend_from_slice(&trial_buf.cars);
                        }
                    }
                    if let Some((to, raw_cost)) = best_meta {
                        places[k] = to;
                        std::mem::swap(&mut tape, &mut best_tape);
                        std::mem::swap(&mut base_buf.cars, &mut best_cs);
                        best_cost = raw_cost;
                        modified = true;
                        presses_moved += 1;
                        scratch.sync_exact_cache(&snap, roll_steps, int_len, p, &tape);
                    }
                }
            }

            // 2. Independent driving-channel switch shifts (with wider handbrake/boost reach) and missing
            // boost-feather pulse/gap search inside [a, b].
            if best_cost >= CHANGE_WORTH {
                let channels: &[Channel] = if boost_ok {
                    &[
                        Channel::Steer,
                        Channel::Throttle,
                        Channel::Handbrake,
                        Channel::Boost,
                    ]
                } else {
                    &[Channel::Steer, Channel::Throttle, Channel::Handbrake]
                };
                for _ in 0..CHANGE_MOVES {
                    step2_ground.clear();
                    for s in &base_buf.cars[..int_len] {
                        step2_ground.push(s.is_on_ground());
                    }
                    let mut best_cand_cost: Option<f32> = None;
                    let mut try_candidate = |ch: Channel, tried: &[Controls]| {
                        if !scratch.roll_exact_cached(&snap, roll_steps, p, tried, &mut trial_buf) {
                            return;
                        }
                        if flags(&trial_buf.cars[int_len - 1]) != end_flags
                            || !flip_dir_ok(&trial_buf.cars[int_len - 1], &target)
                            || !ground_seq_matches(&step2_ground, &trial_buf.cars[..int_len])
                        {
                            return;
                        }
                        let (sim_to, sim_la) = sim_ground_transitions(
                            start.internals.is_on_ground,
                            &trial_buf.cars[..int_len],
                        );
                        if (sim_to, sim_la) != orig_transitions {
                            return;
                        }
                        if ch == Channel::Boost
                            && (trial_buf.cars[int_len - 1].boost - target.boost).abs()
                                > orig_boost_err + 0.02
                        {
                            return;
                        }
                        let new_car = car_error(&trial_buf.cars[int_len - 1], &target);
                        if new_car > orig_car_err + 0.15
                            || !ball_guard_ok(
                                &trial_buf.ball,
                                &orig_ball_end,
                                orig_ball_err,
                                &bts,
                                frames,
                                a,
                                int_len,
                            )
                        {
                            return;
                        }
                        let cost = joint_cost(&trial_buf.cars, &trial_buf.ball);
                        if cost.is_finite()
                            && cost < best_cost - CHANGE_WORTH
                            && best_cand_cost.is_none_or(|other| cost < other)
                        {
                            best_cand_cost = Some(cost);
                            best_tape.clear();
                            best_tape.extend_from_slice(tried);
                            best_cs.clear();
                            best_cs.extend_from_slice(&trial_buf.cars);
                        }
                    };
                    for &ch in channels {
                        let reach = match ch {
                            Channel::Handbrake => HANDBRAKE_REACH,
                            Channel::Boost => BOOST_REACH,
                            _ => CHANGE_REACH,
                        };
                        for at in 1..int_len {
                            if !ch.changed(&tape[at], &tape[at - 1]) {
                                continue;
                            }
                            let lo = at.saturating_sub(reach).max(1);
                            let hi = (at + reach + 1).min(int_len);
                            for to in lo..hi {
                                if to == at {
                                    continue;
                                }
                                tried_tape.clear();
                                tried_tape.extend_from_slice(&tape);
                                let (range, src) = if to > at {
                                    (at..to, tape[at - 1])
                                } else {
                                    (to..at, tape[at])
                                };
                                for r in range {
                                    ch.copy_from(&mut tried_tape[r], &src);
                                }
                                try_candidate(ch, &tried_tape);
                            }
                        }
                    }
                    if boost_ok {
                        let diff = base_buf.cars[int_len - 1].boost - target.boost;
                        let want_on = diff > 0.25 && tape[..int_len].iter().all(|c| !c.boost);
                        let want_off = diff < -0.25 && tape[..int_len].iter().all(|c| c.boost);
                        if want_on || want_off {
                            let width = ((diff.abs() / BOOST_PER_TICK).round() as usize)
                                .clamp(1, int_len.min(6));
                            let step = if int_len > 12 { 2 } else { 1 };
                            let mut pos = 0usize;
                            while pos + width <= int_len {
                                let risky_tail = want_on
                                    && !target.controls.boost
                                    && pos + width == int_len
                                    && width < 12;
                                if !risky_tail {
                                    tried_tape.clear();
                                    tried_tape.extend_from_slice(&tape);
                                    for slot in &mut tried_tape[pos..pos + width] {
                                        slot.boost = want_on;
                                    }
                                    try_candidate(Channel::Boost, &tried_tape);
                                }
                                pos += step;
                            }
                        }
                    }
                    let Some(cost) = best_cand_cost else {
                        break;
                    };
                    std::mem::swap(&mut tape, &mut best_tape);
                    std::mem::swap(&mut base_buf.cars, &mut best_cs);
                    best_cost = cost;
                    modified = true;
                    changes_moved += 1;
                    scratch.sync_exact_cache(&snap, roll_steps, int_len, p, &tape);
                }
            }

            // 3. Regularized continuous 12D LM across grounded, pure-air (preserving dodge/djump press
            // edges), pre-touchdown + post-landing, and pre-takeoff + post-takeoff contact/touch spans.
            const LM_TRIGGER: f32 = 0.4;
            if best_cost >= LM_TRIGGER
                && let Some(prev_jump0) = car_at(frames, a - 1, p).map(|c| c.controls.jump)
            {
                let mut run_lm = |mode: AnalogMode,
                                  span_lo: usize,
                                  span_hi: usize,
                                  cancel_lo: usize,
                                  cancel_rel_y: f32,
                                  tape: &mut Vec<Controls>,
                                  cs: &mut Vec<CarState>,
                                  best_cost: &mut f32,
                                  sync_after: bool| {
                    let span = span_hi.saturating_sub(span_lo);
                    if span < 2 || *best_cost < LM_TRIGGER {
                        return;
                    }
                    orig_ground.clear();
                    for s in &cs[..int_len] {
                        orig_ground.push(s.is_on_ground());
                    }
                    let (dim, prior_w) = match mode {
                        AnalogMode::Ground => (if span >= 4 { 4 } else { 2 }, LM_GROUND_PRIOR),
                        AnalogMode::Air => (if span >= 6 { 6 } else { 3 }, LM_AIR_PRIOR),
                    };
                    let ctx = LmCtx {
                        frames,
                        snap: &snap,
                        p,
                        a,
                        int_len,
                        span_lo,
                        span_hi,
                        cancel_lo,
                        roll_steps,
                        start_ground: start.internals.is_on_ground,
                        orig_ground: &orig_ground,
                        orig_transitions,
                        target: &target,
                        target_rot,
                        end_flags,
                        bts: &bts,
                        orig_ball_end: &orig_ball_end,
                        mode,
                        dim,
                        prior_w,
                        prev_jump0,
                        cancel_rel_y,
                        orig_car_err,
                        orig_lin_err,
                        orig_rot_rad,
                        orig_ball_err,
                    };
                    if let Some(lm_joint) =
                        refine_contact_analog(scratch, &ctx, tape, *best_cost, &mut lm_scratch)
                    {
                        std::mem::swap(tape, &mut lm_scratch.cand_tape);
                        std::mem::swap(cs, &mut lm_scratch.cur_buf.cars);
                        *best_cost = lm_joint;
                        modified = true;
                        analog_fitted += 1;
                        if sync_after {
                            scratch.sync_exact_cache(&snap, roll_steps, int_len, p, tape);
                        }
                    }
                };

                let cancel_span = |cs: &[CarState], lo: usize, hi: usize| -> (usize, f32) {
                    if lo == 0
                        && start.internals.is_flipping
                        && start.internals.flip_relative_torque[1].abs() > 0.01
                    {
                        return (0, start.internals.flip_relative_torque[1]);
                    }
                    let end = hi.min(cs.len());
                    for (idx, s) in cs[lo..end].iter().enumerate() {
                        if s.is_flipping && s.flip_rel_torque.y.abs() > 0.01 {
                            return (lo + idx + 1, s.flip_rel_torque.y);
                        }
                    }
                    (hi, 0.0)
                };

                if start.internals.is_on_ground
                    && target.internals.is_on_ground
                    && !start.internals.is_jumping
                    && !target.internals.is_jumping
                {
                    run_lm(
                        AnalogMode::Ground,
                        0,
                        int_len,
                        int_len,
                        0.0,
                        &mut tape,
                        &mut base_buf.cars,
                        &mut best_cost,
                        false,
                    );
                } else if !start.internals.is_on_ground && !target.internals.is_on_ground {
                    let (cl, cy) = cancel_span(&base_buf.cars, 0, int_len);
                    run_lm(
                        AnalogMode::Air,
                        0,
                        int_len,
                        cl,
                        cy,
                        &mut tape,
                        &mut base_buf.cars,
                        &mut best_cost,
                        false,
                    );
                } else if !start.internals.is_on_ground && target.internals.is_on_ground {
                    let air_end = base_buf.cars[..int_len]
                        .iter()
                        .take_while(|s| !s.is_on_ground())
                        .count();
                    let (cl, cy) = cancel_span(&base_buf.cars, 0, air_end);
                    run_lm(
                        AnalogMode::Air,
                        0,
                        air_end,
                        cl,
                        cy,
                        &mut tape,
                        &mut base_buf.cars,
                        &mut best_cost,
                        false,
                    );
                } else if start.internals.is_on_ground && !target.internals.is_on_ground {
                    if !start.internals.is_jumping {
                        let gnd_end = base_buf.cars[..int_len]
                            .iter()
                            .take_while(|s| s.is_on_ground())
                            .count();
                        run_lm(
                            AnalogMode::Ground,
                            0,
                            gnd_end,
                            gnd_end,
                            0.0,
                            &mut tape,
                            &mut base_buf.cars,
                            &mut best_cost,
                            true,
                        );
                    }
                    let air_start = base_buf.cars[..int_len]
                        .iter()
                        .position(|s| !s.is_on_ground())
                        .unwrap_or(int_len);
                    let (cl, cy) = cancel_span(&base_buf.cars, air_start, int_len);
                    run_lm(
                        AnalogMode::Air,
                        air_start,
                        int_len,
                        cl,
                        cy,
                        &mut tape,
                        &mut base_buf.cars,
                        &mut best_cost,
                        false,
                    );
                }
            }

            if !modified {
                continue;
            }
            for (step, controls) in tape.iter().take(int_len).enumerate() {
                if let Some(Some(car)) = frames[a + step].state.cars.get_mut(p) {
                    car.controls = *controls;
                }
                if let Some(Some(car)) = frames[a + step + 1].state.cars.get_mut(p) {
                    car.previous_controls = *controls;
                }
            }
            for (step, state) in base_buf.cars.iter().enumerate().take(int_len) {
                let new = crate::convert::car(state);
                let Some(Some(car)) = frames[a + step + 1].state.cars.get_mut(p) else {
                    continue;
                };
                car.internals = new.internals;
                if a + step + 1 == b {
                    car.body = target.body;
                } else {
                    car.body = new.body;
                }
            }
        }
    }
    (presses_moved, changes_moved, analog_fitted)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rot_err_vec_matches_axis_angle_and_stays_finite() {
        let id = Mat3A::IDENTITY;
        assert!(rot_err_vec(id, id).length() < 1e-6);

        let target = Mat3A::from_rotation_z(0.3);
        let sim = Mat3A::from_rotation_z(0.3 + std::f32::consts::FRAC_PI_2);
        let err = rot_err_vec(sim, target);
        assert!((err.z - std::f32::consts::FRAC_PI_2).abs() < 1e-4);
        assert!(err.x.abs() < 1e-4 && err.y.abs() < 1e-4);

        let flip = Mat3A::from_rotation_x(std::f32::consts::PI);
        assert!(rot_err_vec(flip, id).is_finite());
    }

    #[test]
    fn solve_small_solves_spd_and_rejects_singular() {
        let mut a = [[0.0f64; 6]; 6];
        a[0][0] = 4.0;
        a[0][1] = 1.0;
        a[1][0] = 1.0;
        a[1][1] = 3.0;
        let b = [1.0, 2.0, 0.0, 0.0, 0.0, 0.0];
        let x = solve_small(a, b, 2).expect("nonsingular");
        assert!((x[0] - 1.0 / 11.0).abs() < 1e-9);
        assert!((x[1] - 7.0 / 11.0).abs() < 1e-9);

        let singular = [[0.0f64; 6]; 6];
        assert!(solve_small(singular, b, 2).is_none());
    }

    #[test]
    fn ground_transitions_counts_takeoffs_and_landings() {
        assert_eq!(
            ground_transitions([true, true, false, false, true].into_iter()),
            (1, 1)
        );
        assert_eq!(
            ground_transitions([true, false, true, false].into_iter()),
            (2, 1)
        );
        assert_eq!(ground_transitions([false, false].into_iter()), (0, 0));
    }

    #[test]
    fn apply_analog_preserves_dodge_edge_and_clamps() {
        let mut base = vec![Controls::default(); 4];
        base[0].throttle = 1.0;
        base[2].jump = true;
        base[2].pitch = -1.0;

        let g = apply_analog(
            &base,
            0,
            4,
            AnalogMode::Ground,
            &[0.5, 0.5, -1.5, -1.5, 0.0, 0.0],
            4,
            false,
        );
        assert!((g[0].throttle - (-0.5)).abs() < 1e-6);
        assert!((g[1].throttle - (-1.0)).abs() < 1e-6);
        assert!((g[0].steer - 0.5).abs() < 1e-6);

        let a = apply_analog(
            &base,
            1,
            4,
            AnalogMode::Air,
            &[0.4, 0.2, 0.1, 0.0, 0.0, 0.0],
            3,
            false,
        );
        // Tick 0 before span_lo stays untouched.
        assert_eq!(a[0].pitch, 0.0);
        // Rising jump edge at step 2 must remain unperturbed.
        assert_eq!(a[2].pitch, -1.0);
        assert_eq!(a[2].yaw, 0.0);
        // Non-edge airborne ticks inside span_lo..span_hi get the delta.
        assert!((a[1].pitch - 0.4).abs() < 1e-6);
        assert!((a[3].pitch - 0.4).abs() < 1e-6);
    }

    #[test]
    fn flip_dir_ok_rejects_opposite_half_space() {
        let mut target = Car::default();
        target.internals.is_flipping = true;
        target.internals.flip_relative_torque = [0.0, 1.0, 0.0];

        let mut same = CarState::default();
        same.flip_rel_torque = Vec3A::new(0.2, 0.9, 0.0);
        assert!(flip_dir_ok(&same, &target));

        let mut opp = CarState::default();
        opp.flip_rel_torque = Vec3A::new(0.0, -0.8, 0.0);
        assert!(!flip_dir_ok(&opp, &target));
    }

    #[test]
    fn ball_guard_blocks_phantom_disturbance_when_no_targets() {
        let mut orig = BallState::default();
        orig.phys.pos = Vec3A::new(100.0, 200.0, 300.0);
        orig.phys.vel = Vec3A::new(500.0, 0.0, 0.0);

        let same = vec![orig, orig];
        assert!(ball_guard_ok(&same, &orig, 0.0, &[], &[], 0, 2));

        let mut hit = orig;
        hit.phys.vel = Vec3A::new(520.0, 0.0, 0.0);
        assert!(!ball_guard_ok(&[orig, hit], &orig, 0.0, &[], &[], 0, 2));
    }

    #[test]
    fn owner_for_row_handles_moved_overlap_without_premature_owner() {
        // Moved updates can overtake a later original update: [10, 20, 22, 30] + [0, +3, +3, 0] -> [10, 23, 25, 30].
        // At row 22 (before placed[1] = 23), owner is 0 (placed[0] = 10), not 1 (placed[1] = 23).
        let placed = [10usize, 23, 25, 30];
        assert_eq!(owner_for_row(&placed, 9), None);
        assert_eq!(owner_for_row(&placed, 10), Some(0));
        assert_eq!(owner_for_row(&placed, 22), Some(0));
        assert_eq!(owner_for_row(&placed, 23), Some(1));
        assert_eq!(owner_for_row(&placed, 24), Some(1));
        assert_eq!(owner_for_row(&placed, 25), Some(2));
        assert_eq!(owner_for_row(&placed, 30), Some(3));
    }

    #[test]
    fn ball_error_includes_spin_error() {
        let target = Body {
            position: [0.0, 0.0, 93.0],
            velocity: [100.0, 0.0, 0.0],
            angular_velocity: [0.0, 0.0, 0.0],
            rotation: [0.0, 0.0, 0.0, 1.0],
        };
        let mut state = BallState::default();
        state.phys.pos = Vec3A::new(0.0, 0.0, 93.0);
        state.phys.vel = Vec3A::new(100.0, 0.0, 0.0);
        assert!(ball_error(&state, &target) < 1e-6);

        state.phys.ang_vel = Vec3A::new(0.0, 2.0, 0.0);
        assert!((ball_error(&state, &target) - 2.0 * BALL_ANG_WEIGHT).abs() < 1e-5);
    }

    #[test]
    fn contact_prefix_resume_matches_full_rollout_bit_exact() {
        let mut cfg = ArenaConfig::new(GameMode::TheVoid);
        cfg.mutators.demo_mode = DemoMode::Disabled;
        cfg.mutators.boost_pads_enabled = false;
        let mut arena = Arena::new_with_config(cfg);
        for _ in 0..restore::EXTRA_HIT_WARMUP_TICKS {
            arena.step_tick();
        }
        arena.add_car(rocketsim::Team::Blue, Hitbox::Octane.config());
        arena.add_car(rocketsim::Team::Orange, Hitbox::Dominus.config());
        let mut scratch = SceneScratch {
            arena,
            hitboxes: vec![Hitbox::Octane, Hitbox::Dominus],
            teams: vec![Team::Blue, Team::Orange],
            subsets: HashMap::new(),
            players: 2,
            tick: restore::EXTRA_HIT_WARMUP_TICKS,
            exact_cache: ContactPrefixCache::default(),
            probe_cache: ContactPrefixCache::default(),
            tmp_snap: SceneSnapshot::default(),
        };
        let steps = 24usize;
        let int_len = 16usize;
        let mut c0 = CarState::DEFAULT;
        c0.phys.pos = Vec3A::new(-180.0, 0.0, 300.0);
        c0.phys.vel = Vec3A::new(1100.0, 0.0, 40.0);
        c0.phys.rot_mat = Mat3A::IDENTITY;
        c0.boost = 80.0;
        let mut c1 = CarState::DEFAULT;
        c1.phys.pos = Vec3A::new(260.0, 25.0, 300.0);
        c1.phys.vel = Vec3A::new(-1050.0, -20.0, 40.0);
        c1.phys.rot_mat = Mat3A::from_rotation_z(std::f32::consts::PI);
        c1.boost = 60.0;
        let mut ball = BallState::default();
        ball.phys.pos = Vec3A::new(0.0, 0.0, 300.0);
        ball.phys.vel = Vec3A::new(0.0, 30.0, 50.0);

        let base_tape = vec![
            Controls {
                pitch: -0.1,
                yaw: 0.15,
                boost: true,
                ..Controls::default()
            };
            steps
        ];
        let other_ctl = rocketsim::CarControls {
            pitch: 0.1,
            yaw: -0.15,
            boost: true,
            ..rocketsim::CarControls::default()
        };
        let mut controls = Vec::with_capacity(steps * 2);
        for c in &base_tape {
            controls.push(restore::controls(c));
            controls.push(other_ctl);
        }
        let snap = SceneSnapshot {
            cars: vec![c0, c1],
            extra_hit_deltas: vec![None, None],
            sim_tick: 400,
            ball,
            controls,
            steps,
            active_mask: 0b11,
        };
        let mut base_buf = RollBuf::default();
        assert!(scratch.seed_and_cache_exact(&snap, steps, int_len, 0, &base_tape, &mut base_buf));
        assert!(
            (base_buf.ball[steps - 1].phys.vel - ball.phys.vel).length() > 100.0,
            "expected multi-car + ball collision"
        );
        let mut cached = RollBuf::default();
        let mut fresh = RollBuf::default();
        for diff_at in [0usize, 1, 5, 11, int_len - 1, steps] {
            let mut cand = base_tape.clone();
            for row in cand.iter_mut().take(int_len).skip(diff_at) {
                row.yaw = -0.3;
                row.roll = 0.2;
            }
            assert!(scratch.roll_exact_cached(&snap, steps, 0, &cand, &mut cached));
            assert!(scratch.roll_snapshot_into(&snap, steps, 0, None, Some(&cand), &mut fresh));
            for k in 0..steps {
                assert_eq!(
                    cached.cars[k].phys.pos.to_array().map(f32::to_bits),
                    fresh.cars[k].phys.pos.to_array().map(f32::to_bits),
                    "diff={diff_at} car[{k}].pos"
                );
                assert_eq!(
                    cached.cars[k].phys.vel.to_array().map(f32::to_bits),
                    fresh.cars[k].phys.vel.to_array().map(f32::to_bits),
                    "diff={diff_at} car[{k}].vel"
                );
                assert_eq!(
                    cached.cars[k].last_extra_hit_tick, fresh.cars[k].last_extra_hit_tick,
                    "diff={diff_at} car[{k}].last_extra_hit_tick"
                );
                assert_eq!(
                    cached.ball[k].phys.pos.to_array().map(f32::to_bits),
                    fresh.ball[k].phys.pos.to_array().map(f32::to_bits),
                    "diff={diff_at} ball[{k}].pos"
                );
                assert_eq!(
                    cached.ball[k].phys.vel.to_array().map(f32::to_bits),
                    fresh.ball[k].phys.vel.to_array().map(f32::to_bits),
                    "diff={diff_at} ball[{k}].vel"
                );
            }
        }
        // Verify `sync_exact_cache` and `build_probe_cache` + `roll_probe_cached` mid-span resume.
        let mut updated = base_tape;
        for row in &mut updated[6..12] {
            row.pitch = 0.35;
        }
        scratch.sync_exact_cache(&snap, steps, int_len, 0, &updated);
        scratch.build_probe_cache(&snap, 4, int_len);
        let mut pert = updated;
        for row in &mut pert[10..int_len] {
            row.roll = -0.25;
        }
        assert!(scratch.roll_probe_cached(&snap, steps, 0, &pert, &mut cached));
        let snap4 = scratch.exact_cache.snaps[4].clone();
        scratch.arena.restore_snapshot(&snap4);
        for step in 4..steps {
            scratch
                .arena
                .set_car_controls(0, restore::controls(&pert[step]));
            scratch.arena.set_car_controls(1, other_ctl);
            scratch.arena.step_tick_probe();
            assert_eq!(
                cached.cars[step].phys.pos.to_array().map(f32::to_bits),
                scratch
                    .arena
                    .get_car_state(0)
                    .phys
                    .pos
                    .to_array()
                    .map(f32::to_bits),
                "probe car[{step}].pos"
            );
            assert_eq!(
                cached.ball[step].phys.vel.to_array().map(f32::to_bits),
                scratch
                    .arena
                    .get_ball_state()
                    .phys
                    .vel
                    .to_array()
                    .map(f32::to_bits),
                "probe ball[{step}].vel"
            );
        }
    }
}
