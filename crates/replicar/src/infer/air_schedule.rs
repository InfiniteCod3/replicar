//! Air schedules: an airborne car's air controls over the interval to its next update, solved as a
//! boundary-value problem on both the rotation and the angular velocity at the end (offline).

use std::collections::HashMap;

use glam::{Mat3A, Vec3A};
use replicar_format::{FrameIndex, PlayerIndex};
use rocketsim::{Arena, BallState, CarBodyConfig, CarControls, CarState};

use super::PressInFlight;
use super::fits::{prepare_ball_mode, seed_car};
use crate::air::{self, AirControls};
use crate::decode::{CarLife, GameState, NetworkCar, NetworkFrame};
use crate::fast_air::{FreeAirCar, in_free_air_oriented};
use crate::hitbox::Hitbox;
use crate::update_ticks::{UpdateTicks, Withheld, quaternion};

/// Below this height (UU) the car is not taken to be in free flight.
const MIN_Z: f32 = 30.0;
/// A solution must reach the end rotation within this (degrees) and angular velocity within this (rad/s).
const ROTATION_TOLERANCE_DEGREES: f32 = 3.0;
const ANGULAR_VELOCITY_TOLERANCE: f32 = 0.5;
/// The end update is looked for this many frames ahead.
const MAX_FRAMES_AHEAD: usize = 24;
/// Span solve refinements for the prior.
const SPAN_REFINEMENTS: usize = 1;
/// Shifts of a flip's start tried on the flip path, in order: beyond three ticks they are rare and cost 20% of a
/// conversion (RESULTS.md, "Code review before the freeze, and what a conversion costs").
const FLIP_START_SHIFTS: [i32; 7] = [0, -1, 1, -2, 2, -3, 3];
/// RocketSim's maximum angular speed of a car (rad/s), applied to a flipping car's end state.
const MAX_ANGULAR_SPEED: f32 = 5.5;

/// A car's air controls tick by tick until `end_tick`: (first sim tick, controls), in order.
#[derive(Debug, Clone, PartialEq)]
pub struct AirSchedule {
    pub player: PlayerIndex,
    pub end_tick: u64,
    pub entries: Vec<(u64, AirControls)>,
}

/// What the simulator knows when it asks for an air schedule.
pub struct AirScheduleQuery<'q> {
    /// The frame of the car's update.
    pub index: usize,
    pub car: &'q NetworkCar,
    /// The car's simulated state after the update.
    pub state: &'q CarState,
    /// The update's ticks before its frame.
    pub ticks_before: u64,
    pub player: PlayerIndex,
    /// The player's hitbox, for the scratch arena of the flip path.
    pub hitbox: Hitbox,
    /// The current sim tick.
    pub now: u64,
}

/// A car's position, rotation, angular velocity, and optional linear velocity updated at `frame`.
fn rotation_at(car: &NetworkCar, frame: usize) -> Option<(Mat3A, Vec3A, Vec3A, Option<Vec3A>)> {
    let at = |f: FrameIndex| f.get() == frame;
    let p = car.body.position.as_ref().filter(|v| at(v.frame))?;
    let r = car.body.rotation.as_ref().filter(|v| at(v.frame))?;
    let w = car
        .body
        .angular_velocity_raw
        .as_ref()
        .filter(|v| at(v.frame))?;
    let v = car
        .body
        .linear_velocity
        .as_ref()
        .filter(|v| at(v.frame))
        .map(|v| Vec3A::from(v.value));
    Some((
        Mat3A::from_quat(quaternion(r.value)?),
        Vec3A::from(w.value) * 0.01,
        Vec3A::from(p.value),
        v,
    ))
}

/// The air schedule from the car's update at `query.index` to its next update with a rotation and angular
/// velocity, with the shift of a flip's start the solution chose. A car in free flight uses the analytic
/// model; a flipping car or one with a pending press (`press`) uses RocketSim itself in `scratch` (refused
/// without one), trying shifts of the flip's start: the first that reaches the end state, else the closest.
/// Refused on the ground, below `MIN_Z`, for a span across a dodge (other than the pending press), a frame out
/// of play or a withheld frame, for a span outside 2-90 ticks, and when the solution does not reach the end
/// state (a contact, a wall, an unseen flip).
pub(super) fn plan(
    frames: &[NetworkFrame],
    ticks: &UpdateTicks,
    overrides: &HashMap<(CarLife, usize), u64>,
    withheld: Withheld,
    query: &AirScheduleQuery,
    press: Option<PressInFlight>,
    scratch: Option<(&mut Arena, &mut bool)>,
) -> Option<(AirSchedule, i32)> {
    let AirScheduleQuery {
        index,
        car,
        state,
        ticks_before,
        player,
        now,
        ..
    } = *query;
    if state.is_on_ground() || ((state.is_flipping || press.is_some()) && scratch.is_none()) {
        return None;
    }
    let first_time = f64::from(frames.first().map_or(0.0, |f| f.time));
    let timeline =
        |frame: usize| ((f64::from(frames[frame].time) - first_time) * 120.0).round() as i64;
    let (rot_a, omega_a, pos_a, _) = rotation_at(car, index)?;
    let in_play = |frame: usize| {
        frames[frame]
            .game_state
            .as_ref()
            .is_some_and(|g| g.value == GameState::Active)
    };
    if pos_a.z < MIN_Z || !in_play(index) {
        return None;
    }
    let same_car = |c: &&NetworkCar| c.life == car.life && c.player == car.player;
    let t_a = timeline(index) - ticks_before as i64;
    let mut prev_dodge = car.inputs.dodge_active_raw.as_ref().map(|d| d.value);
    let mut boost_switched = false;
    let mut end = None;
    for g in index + 1..=(index + MAX_FRAMES_AHEAD).min(frames.len() - 1) {
        if !in_play(g) || withheld.contains(g) {
            return None;
        }
        let other = frames[g].cars.iter().find(same_car)?;
        if other
            .inputs
            .boost_active_raw
            .as_ref()
            .is_some_and(|b| b.frame.get() == g && (b.value % 2 == 1) != state.controls.boost)
        {
            boost_switched = true;
        }
        // Only a rising edge (even -> odd) is a new dodge; replays can re-send the same odd counter mid-flip.
        let dodge_raw = other.inputs.dodge_active_raw.as_ref();
        let dodge_in_span = dodge_raw.is_some_and(|d| {
            d.frame.get() == g && d.value % 2 == 1 && prev_dodge.is_none_or(|p| p % 2 == 0)
        });
        prev_dodge = dodge_raw.map(|d| d.value);
        if dodge_in_span && press.is_none() {
            return None;
        }
        if let Some((rot_b, omega_b, pos_b, vel_b)) = rotation_at(other, g) {
            // The end update's ticks as the simulator applies them: at most the frame's gap.
            let gap = (timeline(g) - timeline(g - 1)).max(0);
            let before = match overrides.get(&(car.life, g)) {
                Some(&fitted) => fitted as i64,
                None => ticks
                    .cars
                    .get(&(car.life, FrameIndex(g as u32)))
                    .copied()
                    .or(ticks.car_median[g])
                    .map_or(gap / 2, i64::from),
            }
            .min(gap);
            let end_boost_fresh = other
                .boost
                .as_ref()
                .filter(|b| b.frame.get() == g)
                .map(|b| b.value);
            end = Some((
                rot_b,
                omega_b,
                pos_b,
                vel_b,
                end_boost_fresh,
                timeline(g) - before,
            ));
            break;
        }
    }
    let (rot_b, omega_b, pos_b, vel_b, end_boost_fresh, t_b) = end?;
    let total = t_b - t_a;
    if pos_b.z < MIN_Z || !(2..=90).contains(&total) {
        return None;
    }
    let total = total as u32;
    let tolerance = ROTATION_TOLERANCE_DEGREES.to_radians();
    // RocketSim 0.4.0 ignores pitch for 0.3 s after a flip ends once the flip clock has started.
    let lock = air::state_pitch_lock_ticks(state.flip_time, state.is_flipping, state.has_flipped);

    // A pending dodge scheduled past `now + total` happens in a later interval: try pure free flight first so
    // the pre-dodge interval still gets a full air schedule instead of falling back to frozen `dodge.base`.
    let deferred_press =
        !state.is_flipping && press.is_some_and(|p| p.start_tick > now + u64::from(total));
    if deferred_press {
        let (segments, solved, rot_error, omega_error) =
            solve_free_flight(rot_a, omega_a, rot_b, omega_b, total, lock, tolerance);
        if rot_error <= tolerance && omega_error <= ANGULAR_VELOCITY_TOLERANCE {
            return Some((build_schedule(player, now, total, &segments, &solved), 0));
        }
        if press.is_some_and(|p| p.start_tick > now + u64::from(total) + 3) {
            return None;
        }
    }

    let (segments, solved, rot_error, omega_error, shift) = match scratch {
        Some((soccar_scratch, soccar_parked)) if state.is_flipping || press.is_some() => {
            // Finite-difference step crossing ~5 asymmetric-int8 quantization steps in RocketSim.
            const FLIP_DIFF: f32 = 0.04;
            let hitbox_config = query.hitbox.config();
            let base_boost = state.controls.boost;
            let base_throttle = state.controls.throttle;
            prepare_ball_mode(soccar_scratch, soccar_parked, None);
            let parked: Option<BallState> = None;
            // Segments of about four ticks; at least two so 6 DOF can satisfy 6 end conditions.
            let parts = total.div_ceil(4).max(2);
            let segments = split_segments(total, parts);
            let constant = (!state.is_flipping)
                .then(|| air::solve_span(rot_a, omega_a, omega_b, total, SPAN_REFINEMENTS));
            let boost_steady = end_boost_fresh.is_none_or(|b| b <= state.boost + 1.0);
            let zdamp_shift = if state.is_flipping
                && press.is_none()
                && !state.is_jumping
                && boost_steady
                && let Some(v_b) = vel_b
            {
                calibrate_flip_time_zdamp(state, rot_a, omega_a, pos_b, v_b, total, soccar_scratch)
            } else {
                None
            };
            let mut shift_order: Vec<i32> = Vec::with_capacity(8);
            if let Some(off) = zdamp_shift {
                shift_order.push(off);
            }
            for &off in &FLIP_START_SHIFTS {
                if !shift_order.contains(&off) {
                    shift_order.push(off);
                }
            }
            let check_press_lin = press.is_some()
                && !state.is_jumping
                && boost_steady
                && !boost_switched
                && vel_b.is_some();
            let mut lin_at_zero: Option<f32> = None;
            let mut zero_within = false;
            let mut best: Option<(Vec<AirControls>, f32, f32, i32, f32)> = None;
            for offset in shift_order {
                if zero_within {
                    let max_off = if lin_at_zero.is_some_and(|l0| l0 >= 6.0) {
                        2
                    } else {
                        1
                    };
                    if offset.abs() > max_off {
                        continue;
                    }
                }
                let mut start = *state;
                start.phys.rot_mat = rot_a;
                start.phys.ang_vel = omega_a;
                let mut press_tick = press.map(|d| d.start_tick);
                if let Some(tick) = press_tick.as_mut() {
                    let shifted = *tick as i64 + i64::from(offset);
                    if shifted <= now as i64 || shifted > now as i64 + i64::from(total) {
                        continue;
                    }
                    *tick = shifted as u64;
                } else {
                    let shifted = start.flip_time + offset as f32 / 120.0;
                    if shifted < 0.0 {
                        continue;
                    }
                    start.flip_time = shifted;
                }
                // Flip-aware prior & bounds: keep pitch inside the active cancel half-space on flipping segments
                // so LM can never drift onto the zero-gradient opposite-sign plateau.
                let (prior, bounds) =
                    flip_prior_and_bounds(&start, now, press, press_tick, &segments, constant);
                let mut last_scratch_seq = 0u64;
                let mut step_seg = |st: &mut FlipStepState, controls: AirControls, n: u32| {
                    flip_step_segment(
                        soccar_scratch,
                        &mut last_scratch_seq,
                        parked.as_ref(),
                        hitbox_config,
                        st,
                        press,
                        press_tick,
                        (base_boost, base_throttle),
                        controls,
                        n,
                    )
                };
                let (solved, rot_error, omega_error) = air::solve_bvp_stepped_bounded(
                    FlipStepState::new(start, now),
                    &mut step_seg,
                    rot_b,
                    omega_b,
                    &segments,
                    &prior,
                    FLIP_DIFF,
                    Some(&bounds),
                );
                let within = rot_error <= tolerance && omega_error <= ANGULAR_VELOCITY_TOLERANCE;
                let cand_lin = if check_press_lin && within {
                    let mut st = FlipStepState::new(start, now);
                    for (ctrl, &n) in solved.iter().zip(&segments) {
                        let _ = flip_step_segment(
                            soccar_scratch,
                            &mut last_scratch_seq,
                            parked.as_ref(),
                            hitbox_config,
                            &mut st,
                            press,
                            press_tick,
                            (base_boost, base_throttle),
                            *ctrl,
                            n,
                        );
                    }
                    let vb = vel_b.unwrap();
                    (st.car.phys.pos - pos_b).length() + 0.1 * (st.car.phys.vel - vb).length()
                } else {
                    f32::INFINITY
                };
                if offset == 0 && within && cand_lin.is_finite() {
                    lin_at_zero = Some(cand_lin);
                }
                let better = rot_error.is_finite()
                    && omega_error.is_finite()
                    && best.as_ref().is_none_or(|b| {
                        let b_within = b.1 <= tolerance && b.2 <= ANGULAR_VELOCITY_TOLERANCE;
                        if zero_within && within {
                            cand_lin.is_finite()
                                && lin_at_zero
                                    .is_some_and(|l0| cand_lin < l0 - 1.5 && cand_lin < l0 * 0.70)
                                && cand_lin < b.4 - 1e-4
                        } else {
                            (within && !b_within)
                                || (within == b_within
                                    && rot_error / tolerance
                                        + omega_error / ANGULAR_VELOCITY_TOLERANCE
                                        < b.1 / tolerance + b.2 / ANGULAR_VELOCITY_TOLERANCE)
                        }
                    });
                if better {
                    best = Some((solved, rot_error, omega_error, offset, cand_lin));
                }
                if within {
                    if check_press_lin && offset == 0 && cand_lin >= 2.0 {
                        zero_within = true;
                    } else if !zero_within {
                        break;
                    }
                }
            }
            let (solved, rot_error, omega_error, shift, _) = best?;
            (segments, solved, rot_error, omega_error, shift)
        }
        _ => {
            let (segments, solved, rot_error, omega_error) =
                solve_free_flight(rot_a, omega_a, rot_b, omega_b, total, lock, tolerance);
            (segments, solved, rot_error, omega_error, 0)
        }
    };
    // Written so that a NaN solution is refused too.
    if !(rot_error <= tolerance && omega_error <= ANGULAR_VELOCITY_TOLERANCE) {
        return None;
    }
    Some((
        build_schedule(player, now, total, &segments, &solved),
        shift,
    ))
}

fn split_segments(total: u32, parts: u32) -> Vec<u32> {
    (0..parts)
        .map(|i| total * (i + 1) / parts - total * i / parts)
        .collect()
}

fn build_schedule(
    player: PlayerIndex,
    now: u64,
    total: u32,
    segments: &[u32],
    solved: &[AirControls],
) -> AirSchedule {
    let mut entries = Vec::with_capacity(segments.len());
    let mut tick = now + 1;
    for (controls, n) in solved.iter().zip(segments) {
        entries.push((tick, *controls));
        tick += u64::from(*n);
    }
    AirSchedule {
        player,
        end_tick: now + u64::from(total),
        entries,
    }
}

/// Free-flight BVP: segments of ~4 ticks, falling back to 2 segments on short 2-4 tick spans when 1 segment
/// (3 DOF for 6 end constraints) leaves noticeable rotation or angular-velocity error.
fn solve_free_flight(
    rot_a: Mat3A,
    omega_a: Vec3A,
    rot_b: Mat3A,
    omega_b: Vec3A,
    total: u32,
    lock: u32,
    tolerance: f32,
) -> (Vec<u32>, Vec<AirControls>, f32, f32) {
    let parts = total.div_ceil(4).max(1);
    let segments = split_segments(total, parts);
    let constant = air::solve_span(rot_a, omega_a, omega_b, total, SPAN_REFINEMENTS);
    let prior = vec![constant; segments.len()];
    let (solved, rot_error, omega_error) =
        air::solve_bvp(rot_a, omega_a, rot_b, omega_b, &segments, &prior, lock);
    if parts == 1
        && total >= 2
        && (!rot_error.is_finite()
            || rot_error > 0.25f32.to_radians()
            || !omega_error.is_finite()
            || omega_error > 0.04)
    {
        let segs2 = split_segments(total, 2);
        let prior2 = vec![constant; 2];
        let (solved2, rot2, omega2) =
            air::solve_bvp(rot_a, omega_a, rot_b, omega_b, &segs2, &prior2, lock);
        if rot2.is_finite() && omega2.is_finite() {
            let within1 = rot_error <= tolerance && omega_error <= ANGULAR_VELOCITY_TOLERANCE;
            let within2 = rot2 <= tolerance && omega2 <= ANGULAR_VELOCITY_TOLERANCE;
            let better = (within2 && !within1)
                || (within2 == within1
                    && (!rot_error.is_finite()
                        || !omega_error.is_finite()
                        || rot2 / tolerance + omega2 / ANGULAR_VELOCITY_TOLERANCE
                            < rot_error / tolerance + omega_error / ANGULAR_VELOCITY_TOLERANCE));
            if better {
                return (segs2, solved2, rot2, omega2);
            }
        }
    }
    (segments, solved, rot_error, omega_error)
}

/// Per-segment prior and parameter bounds for a flipping car or pending dodge press: in segments where flip
/// torque acts (and pitch remains locked after flip torque until `0.95 s`), seed and bound pitch into the active
/// cancel half-space so the Jacobian never hits the dead opposite-sign plateau.
fn flip_prior_and_bounds(
    start: &CarState,
    now: u64,
    press: Option<PressInFlight>,
    press_tick: Option<u64>,
    segments: &[u32],
    free_prior: Option<AirControls>,
) -> (Vec<AirControls>, Vec<(f32, f32)>) {
    const TORQUE_TIME: f32 = rocketsim::consts::car::flip::TORQUE_TIME;
    const LOCK_END_TIME: f32 = TORQUE_TIME + rocketsim::consts::car::flip::PITCHLOCK_EXTRA_TIME;
    let half_bounds = |sign: f32| -> (f32, f32) {
        if sign > 0.0 {
            (0.0, 1.0)
        } else if sign < 0.0 {
            (-1.0, 0.0)
        } else {
            (-1.0, 1.0)
        }
    };
    let mut prior = Vec::with_capacity(segments.len());
    let mut bounds = Vec::with_capacity(segments.len() * 3);
    if start.is_flipping {
        let sign = if start.flip_rel_torque.y != 0.0 {
            start.flip_rel_torque.y.signum()
        } else {
            0.0
        };
        let mut elapsed = 0u32;
        for &n in segments {
            let t0 = start.flip_time + elapsed as f32 / 120.0;
            elapsed += n;
            let t1 = start.flip_time + elapsed as f32 / 120.0;
            let active_cancel = sign != 0.0 && t0 < TORQUE_TIME && t1 < LOCK_END_TIME;
            prior.push(AirControls {
                pitch: if active_cancel { 0.5 * sign } else { 0.0 },
                yaw: 0.0,
                roll: 0.0,
            });
            let pitch_bounds = if active_cancel {
                half_bounds(sign)
            } else {
                (-1.0, 1.0)
            };
            bounds.extend_from_slice(&[pitch_bounds, (-1.0, 1.0), (-1.0, 1.0)]);
        }
        return (prior, bounds);
    }
    let cancel_sign = press.map_or(0.0, |p| {
        if p.pitch.abs() > 0.1 {
            (-p.pitch).signum()
        } else {
            0.0
        }
    });
    let before_ctrl = free_prior.unwrap_or_default();
    let mut tick = now;
    for &n in segments {
        let seg_start = tick;
        let seg_end = tick + u64::from(n);
        tick = seg_end;
        let strictly_after = press_tick.is_some_and(|at| seg_start >= at);
        let touches_after = press_tick.is_some_and(|at| seg_end > at);
        let within_lock = press_tick
            .is_some_and(|at| (seg_end.saturating_sub(at)) as f32 / 120.0 < LOCK_END_TIME);
        if touches_after {
            prior.push(AirControls {
                pitch: 0.5 * cancel_sign,
                yaw: 0.0,
                roll: 0.0,
            });
        } else {
            prior.push(before_ctrl);
        }
        let pitch_bounds = if strictly_after && cancel_sign != 0.0 && within_lock {
            half_bounds(cancel_sign)
        } else {
            (-1.0, 1.0)
        };
        bounds.extend_from_slice(&[pitch_bounds, (-1.0, 1.0), (-1.0, 1.0)]);
    }
    (prior, bounds)
}

/// State threaded across consecutive BVP segments in [`flip_step_segment`], preserving RocketSim 0.4.0's
/// `flip_clock_started` bit and reusing the active [`FreeAirCar`] or `scratch` arena without re-seeding.
#[derive(Clone)]
struct FlipStepState {
    car: CarState,
    tick: u64,
    flip_clock_started: bool,
    fast: Option<FreeAirCar>,
    scratch_seq: Option<u64>,
}

impl FlipStepState {
    fn new(car: CarState, tick: u64) -> Self {
        let flip_clock_started = car.flip_time > 0.0 || car.is_flipping || car.has_flipped;
        Self {
            car,
            tick,
            flip_clock_started,
            fast: None,
            scratch_seq: None,
        }
    }
}

/// Steps one segment of a flipping car from `state`, updating `state` in place and returning the end
/// rotation and angular velocity limited to RocketSim's maximum. Uses pure-Rust [`FreeAirCar`] when the
/// entire segment stays strictly inside the Soccar free-air interior, falling back to `scratch` otherwise
/// while preserving `flip_clock_started` across segments and Jacobian rewinds.
#[allow(clippy::too_many_arguments)]
fn flip_step_segment(
    scratch: &mut Arena,
    last_scratch_seq: &mut u64,
    parked: Option<&BallState>,
    hitbox_config: CarBodyConfig,
    state: &mut FlipStepState,
    press: Option<PressInFlight>,
    press_tick: Option<u64>,
    (base_boost, base_throttle): (bool, f32),
    controls: AirControls,
    n: u32,
) -> (Mat3A, Vec3A) {
    let ctrl_at = |tick: u64| {
        let mut c = CarControls {
            pitch: controls.pitch,
            yaw: controls.yaw,
            roll: controls.roll,
            boost: base_boost,
            throttle: base_throttle,
            ..CarControls::default()
        };
        if let (Some(d), Some(at)) = (press, press_tick)
            && tick == at
        {
            c.jump = true;
            c.pitch = d.pitch;
            c.yaw = d.yaw;
            c.roll = 0.0;
        }
        c
    };

    let fast_init = state.fast.or_else(|| {
        (FreeAirCar::can_start(&state.car)
            && in_free_air_oriented(state.car.phys.pos, state.car.phys.rot_mat, &hitbox_config))
        .then(|| {
            FreeAirCar::with_flip_clock_started(state.car, hitbox_config, state.flip_clock_started)
        })
    });
    if let Some(mut fast) = fast_init {
        let mut tick = state.tick;
        let mut all_free = true;
        for _ in 0..n {
            tick += 1;
            fast.step_tick(ctrl_at(tick));
            if !in_free_air_oriented(fast.state.phys.pos, fast.state.phys.rot_mat, &hitbox_config) {
                all_free = false;
                break;
            }
        }
        if all_free {
            state.car = fast.state;
            state.tick = tick;
            state.flip_clock_started = fast.flip_clock_started();
            state.fast = Some(fast);
            state.scratch_seq = None;
            let mut omega = state.car.phys.ang_vel;
            let speed = omega.length();
            if speed > MAX_ANGULAR_SPEED {
                omega *= MAX_ANGULAR_SPEED / speed;
            }
            return (state.car.phys.rot_mat, omega);
        }
    }

    if state.scratch_seq != Some(*last_scratch_seq) {
        scratch.clear_persistent_manifolds();
        scratch.reset_car_transient_contacts(0);
        if let Some(p) = parked {
            scratch.set_ball_state(*p);
        }
        let saved_flip_time = state.car.flip_time;
        let preserve_unstarted = !state.flip_clock_started
            && !state.car.is_flipping
            && !state.car.has_flipped
            && saved_flip_time > 0.0;
        let mut seed = state.car;
        if preserve_unstarted {
            seed.flip_time = 0.0;
        }
        seed_car(scratch, seed, state.tick);
        if preserve_unstarted {
            scratch.edit_car_state(0, |s| s.flip_time = saved_flip_time);
        }
    }
    for _ in 0..n {
        state.tick += 1;
        scratch.set_car_controls(0, ctrl_at(state.tick));
        scratch.step_tick();
        let cur = scratch.get_car_state(0);
        if cur.is_flipping || cur.has_flipped {
            state.flip_clock_started = true;
        }
    }
    *last_scratch_seq += 1;
    state.car = *scratch.get_car_state(0);
    state.fast = None;
    state.scratch_seq = Some(*last_scratch_seq);
    let mut omega = state.car.phys.ang_vel;
    let speed = omega.length();
    if speed > MAX_ANGULAR_SPEED {
        omega *= MAX_ANGULAR_SPEED / speed;
    }
    (state.car.phys.rot_mat, omega)
}

/// Calibrates an ongoing flip's `flip_time` (in integer ticks) from RocketSim's vertical flip-damping clock
/// (`flip_time in [0.15, 0.65]` when `vel.z < 0 || flip_time < 0.21`), where a 1-tick mismatch shifts `vel.z`
/// by 35%. Only triggers when XY velocity agrees cleanly (no contact or boost mismatch) and shifting `flip_time`
/// slashes vertical error sharply.
fn calibrate_flip_time_zdamp(
    state: &CarState,
    rot_a: Mat3A,
    omega_a: Vec3A,
    pos_b: Vec3A,
    vel_b: Vec3A,
    total: u32,
    scratch: &Arena,
) -> Option<i32> {
    use rocketsim::consts::{TICK_TIME, car as car_consts};
    if state.flip_time >= 0.30
        || state.flip_time + total as f32 * TICK_TIME < 0.10
        || (state.phys.vel.z.abs() <= 30.0 && vel_b.z.abs() <= 30.0)
    {
        return None;
    }
    let mutators = &scratch.get_config().mutators;
    let gravity_z = mutators.gravity.z;
    let boost_accel = mutators.boost_accel_ground;
    let boost_used = mutators.boost_used_per_second;
    let axes = air::fly_flip_axes(
        rot_a,
        omega_a,
        &[(
            AirControls {
                pitch: state.controls.pitch,
                yaw: state.controls.yaw,
                roll: state.controls.roll,
            },
            total,
        )],
        air::FlipKinematics {
            is_flipping: state.is_flipping,
            has_flipped: state.has_flipped,
            flip_time: state.flip_time,
            flip_rel_torque: state.flip_rel_torque,
        },
    );
    let sim = |offset: i32| -> Option<(Vec3A, Vec3A)> {
        let mut flip_time = state.flip_time + offset as f32 * TICK_TIME;
        if flip_time < 0.0 {
            return None;
        }
        let mut pos = state.phys.pos;
        let mut vel = state.phys.vel;
        let mut boost_amt = state.boost;
        let mut is_boosting = state.is_boosting;
        let mut boosting_time = state.boosting_time;
        let mut is_flipping = state.is_flipping;
        let want_boost = state.controls.boost;
        let thr_in = state.controls.throttle.clamp(-1.0, 1.0);
        for &(fwd, _) in &axes {
            let speed = vel.length();
            if speed > car_consts::MAX_SPEED {
                vel *= car_consts::MAX_SPEED / speed;
            }
            if is_flipping
                && (car_consts::flip::Z_DAMP_START..=car_consts::flip::TORQUE_TIME)
                    .contains(&flip_time)
                && (vel.z < 0.0 || flip_time < car_consts::flip::Z_DAMP_END)
            {
                let dv = (-vel.z) * car_consts::flip::Z_DAMP_120;
                if dv.abs() >= car_consts::flip::Z_DAMP_MIN_SPEED {
                    vel.z += dv;
                }
            }
            if is_flipping {
                let still = state.has_flipped && flip_time < car_consts::flip::TORQUE_TIME;
                is_flipping = still;
                flip_time = if still {
                    flip_time + TICK_TIME
                } else {
                    TICK_TIME
                };
            } else {
                flip_time += TICK_TIME;
            }
            let thr_scale = if is_boosting { 1.0 } else { thr_in };
            if thr_scale != 0.0 {
                vel += fwd * (car_consts::drive::THROTTLE_AIR_ACCEL * thr_scale * TICK_TIME);
            }
            if is_boosting {
                boost_amt = (boost_amt - boost_used * TICK_TIME).max(0.0);
                let depleted = boost_amt == 0.0;
                let latch_expired = !want_boost && boosting_time >= car_consts::boost::MIN_TIME;
                if depleted || latch_expired {
                    is_boosting = false;
                    boosting_time = 0.0;
                } else {
                    boosting_time += TICK_TIME;
                    vel += fwd * (boost_accel * TICK_TIME);
                }
            } else if want_boost && boost_amt > 0.0 {
                is_boosting = true;
                boosting_time += TICK_TIME;
                vel += fwd * (boost_accel * TICK_TIME);
            } else {
                is_boosting = false;
                boosting_time = 0.0;
            }
            vel.z += gravity_z * TICK_TIME;
            pos += vel * TICK_TIME;
        }
        let speed = vel.length();
        if speed > car_consts::MAX_SPEED {
            vel *= car_consts::MAX_SPEED / speed;
        }
        Some((pos, vel))
    };
    let (p0, v0) = sim(0)?;
    if !(p0.is_finite() && v0.is_finite()) {
        return None;
    }
    let dv_xy_0 = (v0 - vel_b).truncate().length();
    let dv_z_0 = (v0.z - vel_b.z).abs();
    if dv_xy_0 >= 35.0 || dv_z_0 <= 20.0 {
        return None;
    }
    let z_cost = |p: Vec3A, v: Vec3A| (p.z - pos_b.z).abs() + 0.1 * (v.z - vel_b.z).abs();
    let base_z_cost = z_cost(p0, v0);
    let mut best: Option<(i32, f32, f32, f32)> = None;
    for offset in -4i32..=12 {
        let Some((p, v)) = sim(offset) else {
            continue;
        };
        let cost = z_cost(p, v);
        if !cost.is_finite() {
            continue;
        }
        let score = cost + 0.02 * offset.abs() as f32;
        if best.is_none_or(|b| score < b.1 - 1e-4) {
            best = Some((offset, score, cost, (v.z - vel_b.z).abs()));
        }
    }
    let (offset, _, best_cost, best_dvz) = best?;
    if offset != 0 && best_cost < 4.5 && best_cost < base_z_cost * 0.45 && best_dvz < 15.0 {
        Some(offset)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rocketsim::{ArenaConfig, GameMode, Team};

    /// `calibrate_flip_time_zdamp` recovers exact positive and negative tick offsets of `flip_time` against live
    /// RocketSim across the `Z_DAMP_START = 0.15 s` boundary.
    #[test]
    fn calibrate_flip_time_zdamp_recovers_offsets() {
        let mut cfg = ArenaConfig::new(GameMode::TheVoid);
        cfg.rng_seed = Some(0);
        let mut arena = Arena::new_with_config(cfg);
        arena.add_car(Team::Blue, Hitbox::Octane.config());
        let mut ball = BallState::default();
        ball.phys.pos = Vec3A::new(0.0, 0.0, 1800.0);
        arena.set_ball_state(ball);

        let mut true_start = CarState::default();
        true_start.phys.pos = Vec3A::new(0.0, 0.0, 600.0);
        true_start.phys.vel = Vec3A::new(1000.0, -400.0, -900.0);
        true_start.phys.rot_mat = Mat3A::IDENTITY;
        true_start.phys.ang_vel = Vec3A::new(0.0, 4.0, 0.0);
        true_start.has_jumped = true;
        true_start.has_flipped = true;
        true_start.is_flipping = true;
        true_start.flip_time = 0.117; // 14 ticks into flip
        true_start.flip_rel_torque = Vec3A::new(0.0, 1.0, 0.0);
        arena.seed_car_state(0, true_start);
        arena.refresh_car_contacts(0);
        let total = 8u32;
        for _ in 0..total {
            arena.set_car_controls(0, CarControls::default());
            arena.step_tick();
        }
        let end = *arena.get_car_state(0);

        for wrong_shift in [-3i32, 2] {
            let mut stale = true_start;
            stale.flip_time = true_start.flip_time + wrong_shift as f32 / 120.0;
            let recovered = calibrate_flip_time_zdamp(
                &stale,
                stale.phys.rot_mat,
                stale.phys.ang_vel,
                end.phys.pos,
                end.phys.vel,
                total,
                &arena,
            );
            assert_eq!(recovered, Some(-wrong_shift), "wrong_shift={wrong_shift}");
        }
    }

    /// Multi-segment `flip_step_segment` starting at `flip_time == 0.0 && !has_flipped && !is_flipping`
    /// with a dodge in segment `>= 1` must preserve `flip_clock_started == false` across segment
    /// boundaries (both on the `FreeAirCar` path and on consecutive / rewound `scratch` fallbacks)
    /// so pitch stays unlocked before the dodge fires.
    #[test]
    fn flip_step_segment_preserves_unstarted_flip_clock_across_segments() {
        let hitbox_config = Hitbox::Octane.config();
        let make_arena = || {
            let mut cfg = ArenaConfig::new(GameMode::TheVoid);
            cfg.rng_seed = Some(0);
            let mut arena = Arena::new_with_config(cfg);
            arena.add_car(Team::Blue, hitbox_config);
            let mut ball = BallState::default();
            ball.phys.pos = Vec3A::new(5200.0, 5600.0, 1800.0);
            arena.set_ball_state(ball);
            arena.sleep_ball();
            arena
        };

        let press = Some(PressInFlight {
            start_tick: 9,
            pitch: -1.0,
            yaw: 0.0,
        });
        let press_tick = Some(9u64);
        let segs = [
            (
                AirControls {
                    pitch: 1.0,
                    yaw: 0.25,
                    roll: 0.0,
                },
                4u32,
            ),
            (
                AirControls {
                    pitch: 1.0,
                    yaw: -0.25,
                    roll: 0.0,
                },
                4u32,
            ),
            (
                AirControls {
                    pitch: 0.5,
                    yaw: 0.0,
                    roll: 0.2,
                },
                4u32,
            ),
        ];

        // Case 1: interior free-air pose (`FreeAirCar` path); Case 2: outside free-air interior
        // (`scratch` fallback, exercising both consecutive segments and Jacobian rewind).
        for (label, pos) in [
            ("free_air", Vec3A::new(0.0, 0.0, 700.0)),
            ("scratch_fallback", Vec3A::new(0.0, 0.0, 1980.0)),
        ] {
            let mut start = CarState::DEFAULT;
            start.set_contact_flags(false, [false; 4]);
            start.phys.pos = pos;
            start.phys.vel = Vec3A::new(400.0, 0.0, 100.0);
            start.phys.rot_mat = Mat3A::IDENTITY;
            start.phys.ang_vel = Vec3A::ZERO;
            start.has_jumped = true;
            start.is_jumping = false;
            start.has_flipped = false;
            start.is_flipping = false;
            start.flip_time = 0.0;

            let mut truth = make_arena();
            truth.clear_persistent_manifolds();
            truth.reset_car_transient_contacts(0);
            truth.seed_car_state(0, start);
            truth.refresh_car_sticky_gate(0);
            let mut t = 0u64;
            let mut seg1_end_truth = (Mat3A::IDENTITY, Vec3A::ZERO);
            for (seg_idx, &(ctrl, n)) in segs.iter().enumerate() {
                for _ in 0..n {
                    t += 1;
                    let mut c = CarControls {
                        pitch: ctrl.pitch,
                        yaw: ctrl.yaw,
                        roll: ctrl.roll,
                        ..CarControls::default()
                    };
                    if Some(t) == press_tick {
                        c.jump = true;
                        c.pitch = -1.0;
                        c.yaw = 0.0;
                        c.roll = 0.0;
                    }
                    truth.set_car_controls(0, c);
                    truth.step_tick();
                }
                if seg_idx == 1 {
                    let s = truth.get_car_state(0);
                    let mut w = s.phys.ang_vel;
                    let sp = w.length();
                    if sp > MAX_ANGULAR_SPEED {
                        w *= MAX_ANGULAR_SPEED / sp;
                    }
                    seg1_end_truth = (s.phys.rot_mat, w);
                }
            }
            let truth_end = *truth.get_car_state(0);
            let mut truth_w = truth_end.phys.ang_vel;
            let sp = truth_w.length();
            if sp > MAX_ANGULAR_SPEED {
                truth_w *= MAX_ANGULAR_SPEED / sp;
            }
            assert!(
                truth_end.is_flipping && truth_end.has_flipped,
                "{label}: expected dodge in segment 2"
            );

            let mut scratch = make_arena();
            let mut seq = 0u64;
            let mut st = FlipStepState::new(start, 0);
            let mut seg1_start = st.clone();
            let mut out = (Mat3A::IDENTITY, Vec3A::ZERO);
            for (seg_idx, &(ctrl, n)) in segs.iter().enumerate() {
                if seg_idx == 1 {
                    assert!(
                        !st.flip_clock_started && st.car.flip_time > 0.0,
                        "{label}: seg 1 must enter with flip_time > 0 and flip_clock_started == false"
                    );
                    seg1_start = st.clone();
                }
                out = flip_step_segment(
                    &mut scratch,
                    &mut seq,
                    None,
                    hitbox_config,
                    &mut st,
                    press,
                    press_tick,
                    (false, 0.0),
                    ctrl,
                    n,
                );
                if seg_idx == 1 {
                    assert_eq!(out.0, seg1_end_truth.0, "{label}: seg 1 rot mismatch");
                    assert_eq!(out.1, seg1_end_truth.1, "{label}: seg 1 omega mismatch");
                    assert!(
                        !st.flip_clock_started,
                        "{label}: clock must still be unstarted after seg 1"
                    );
                }
            }
            assert!(
                st.flip_clock_started,
                "{label}: dodge in seg 2 must start clock"
            );
            assert_eq!(out.0, truth_end.phys.rot_mat, "{label}: final rot mismatch");
            assert_eq!(out.1, truth_w, "{label}: final omega mismatch");

            // Simulate a Jacobian rewind back to `seg1_start` (forces re-seeding on `scratch` path).
            let mut rewound = seg1_start;
            let mut rewound_out = (Mat3A::IDENTITY, Vec3A::ZERO);
            for &(ctrl, n) in &segs[1..] {
                rewound_out = flip_step_segment(
                    &mut scratch,
                    &mut seq,
                    None,
                    hitbox_config,
                    &mut rewound,
                    press,
                    press_tick,
                    (false, 0.0),
                    ctrl,
                    n,
                );
            }
            assert_eq!(
                rewound_out.0, truth_end.phys.rot_mat,
                "{label}: rewound rot mismatch"
            );
            assert_eq!(rewound_out.1, truth_w, "{label}: rewound omega mismatch");
        }
    }
}
