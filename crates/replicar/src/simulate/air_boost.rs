//! Span-based airborne boost and throttle timing between consecutive car body updates.
//!
//! Single-frame `plan_air_boost` / `plan_air_throttle` only see boost or throttle changes that land on the
//! exact same network frame as a `linear_velocity` update, and skip leading (remote) cars altogether. Over
//! half of airborne boost toggles arrive on intermediate frames without a body update, leaving them untimed.
//!
//! At each airborne body update we look ahead to the car's next body update, reconstruct per-tick forward
//! axes from the active air schedule (or constant air controls), and time boost/throttle switches across the
//! full span `[now + 1 ..= end_tick]` using RocketSim's exact air boost/throttle/latch/speed-limit dynamics.

use glam::Vec3A;
use replicar_format::{FrameIndex, PlayerIndex};
use rocketsim::consts::{TICK_TIME, car as car_consts};

use super::updates::network_controls;
use super::{FrameContext, LEAD_MIN_SHIFT, Simulator};
use crate::air::{self, AirControls};
use crate::decode::{GameState, NetworkCar, NetworkFrame};

/// Longest update-to-update span (ticks) timed by the analytic air integrator.
const MAX_SPAN_TICKS: usize = 60;
/// Maximum frames scanned ahead for the car's next body update.
const MAX_FRAMES_AHEAD: usize = 24;
/// Minimum end height (UU) for an airborne span schedule.
const MIN_END_Z: f32 = 25.0;
/// Maximum residual cost `pos_err + 0.1 * vel_err` accepted for a boost fit (rejects unmodeled contacts).
const MAX_BOOST_COST: f32 = 12.0;
/// Minimum improvement over the baseline boost tape required to install a boost schedule.
const MIN_BOOST_GAIN: f32 = 0.15;
/// Maximum residual cost accepted for an air throttle fit.
const MAX_THROTTLE_COST: f32 = 5.0;
/// Minimum improvement over the baseline throttle tape required to install a throttle schedule.
const MIN_THROTTLE_GAIN: f32 = 0.02;

/// An airborne car's boost control over `[start..=end_tick]`, with up to two switch ticks.
#[derive(Debug, Clone, Copy)]
pub(super) struct AirBoostSchedule {
    pub(super) player: PlayerIndex,
    pub(super) end_tick: u64,
    initial: bool,
    switches: [(u64, bool); 2],
    switch_count: usize,
}

impl AirBoostSchedule {
    fn value_at(&self, sim_tick: u64) -> bool {
        let mut value = self.initial;
        for &(tick, next) in &self.switches[..self.switch_count] {
            if sim_tick >= tick {
                value = next;
            }
        }
        value
    }
}

/// An airborne car's throttle control over `[start..=end_tick]`, with at most one switch tick.
#[derive(Debug, Clone, Copy)]
pub(super) struct AirThrottleSchedule {
    pub(super) player: PlayerIndex,
    pub(super) end_tick: u64,
    initial: f32,
    switch: Option<(u64, f32)>,
}

impl AirThrottleSchedule {
    fn value_at(&self, sim_tick: u64) -> f32 {
        match self.switch {
            Some((tick, next)) if sim_tick >= tick => next,
            _ => self.initial,
        }
    }
}

/// RocketSim 0.4.0 free-flight linear integration (gravity, air throttle, boost force, 0.1 s boost latch,
/// boost consumption, and 2,300 UU/s speed limit) along tick-start `forwards`.
#[derive(Clone, Copy)]
struct AirPhysics {
    gravity_z: f32,
    boost_accel: f32,
    boost_used_per_sec: f32,
    jump_accel: f32,
}

#[derive(Clone, Copy)]
struct AirStart {
    pos: Vec3A,
    vel: Vec3A,
    boost: f32,
    is_boosting: bool,
    boosting_time: f32,
    is_jumping: bool,
    jump_ticks: u32,
    jump_hold_broken: bool,
    jump_held: bool,
    is_flipping: bool,
    has_flipped: bool,
    flip_time: f32,
}

impl AirStart {
    fn from_state(state: &rocketsim::CarState, jump_held: bool) -> Self {
        Self {
            pos: state.phys.pos,
            vel: state.phys.vel,
            boost: state.boost,
            is_boosting: state.is_boosting,
            boosting_time: state.boosting_time,
            is_jumping: state.is_jumping,
            jump_ticks: state.jump_ticks,
            jump_hold_broken: state.jump_hold_broken,
            jump_held,
            is_flipping: state.is_flipping,
            has_flipped: state.has_flipped,
            flip_time: state.flip_time,
        }
    }
}

fn sim_air_linear(
    start: AirStart,
    axes: &[(Vec3A, Vec3A)],
    boosts: &[bool],
    throttles: &[f32],
    phys: AirPhysics,
) -> (Vec3A, Vec3A, f32) {
    const AIR_THROTTLE: f32 = car_consts::drive::THROTTLE_AIR_ACCEL;
    const BOOST_MIN_TIME: f32 = car_consts::boost::MIN_TIME;
    const MAX_SPEED: f32 = car_consts::MAX_SPEED;
    const JUMP_MIN_TICKS: u32 = car_consts::jump::MIN_TICKS;
    const JUMP_MAX_TICKS: u32 = car_consts::jump::MAX_TICKS;
    const FLIP_TORQUE_TIME: f32 = car_consts::flip::TORQUE_TIME;
    const FLIP_Z_DAMP_START: f32 = car_consts::flip::Z_DAMP_START;
    const FLIP_Z_DAMP_END: f32 = car_consts::flip::Z_DAMP_END;
    const FLIP_Z_DAMP_120: f32 = car_consts::flip::Z_DAMP_120;
    let mut pos = start.pos;
    let mut vel = start.vel;
    let mut boost_amt = start.boost;
    let mut is_boosting = start.is_boosting;
    let mut boosting_time = start.boosting_time;
    let mut is_jumping = start.is_jumping;
    let mut jump_ticks = start.jump_ticks;
    let mut jump_hold_broken = start.jump_hold_broken;
    let mut is_flipping = start.is_flipping;
    let mut flip_time = start.flip_time;
    for i in 0..axes.len() {
        let speed = vel.length();
        if speed > MAX_SPEED {
            vel *= MAX_SPEED / speed;
        }
        // Pre-pass vertical flip damping (`apply_flip_zdamp_prepass`).
        if is_flipping
            && (FLIP_Z_DAMP_START..=FLIP_TORQUE_TIME).contains(&flip_time)
            && (vel.z < 0.0 || flip_time < FLIP_Z_DAMP_END)
        {
            let dv = (-vel.z) * FLIP_Z_DAMP_120;
            if dv.abs() >= car_consts::flip::Z_DAMP_MIN_SPEED {
                vel.z += dv;
            }
        }
        let (fwd, up) = axes[i];
        // Held jump acceleration (`update_jump`).
        jump_ticks += 1;
        if is_jumping {
            if !start.jump_held {
                jump_hold_broken = true;
            }
            is_jumping = jump_ticks <= JUMP_MIN_TICKS
                || (!jump_hold_broken && start.jump_held && jump_ticks <= JUMP_MAX_TICKS);
            if !is_jumping {
                jump_ticks = 1;
            }
        }
        if is_jumping {
            vel += up * (phys.jump_accel * TICK_TIME);
        }
        // Flip timer progression (`update_double_jump_or_flip`).
        if is_flipping {
            let still = start.has_flipped && flip_time < FLIP_TORQUE_TIME;
            is_flipping = still;
            flip_time = if still {
                flip_time + TICK_TIME
            } else {
                TICK_TIME
            };
        } else {
            flip_time += TICK_TIME;
        }
        // RocketSim runs `update_air_torque` before `update_boost`, so air throttle sees the prior `is_boosting`.
        let thr_scale = if is_boosting {
            1.0
        } else {
            throttles[i].clamp(-1.0, 1.0)
        };
        if thr_scale != 0.0 {
            vel += fwd * (AIR_THROTTLE * thr_scale * TICK_TIME);
        }
        if is_boosting {
            boost_amt = (boost_amt - phys.boost_used_per_sec * TICK_TIME).max(0.0);
            let depleted = boost_amt == 0.0;
            let latch_expired = !boosts[i] && boosting_time >= BOOST_MIN_TIME;
            if depleted || latch_expired {
                is_boosting = false;
                boosting_time = 0.0;
            } else {
                is_boosting = true;
                boosting_time += TICK_TIME;
                vel += fwd * (phys.boost_accel * TICK_TIME);
            }
        } else if boosts[i] && boost_amt > 0.0 {
            is_boosting = true;
            boosting_time += TICK_TIME;
            vel += fwd * (phys.boost_accel * TICK_TIME);
        } else {
            is_boosting = false;
            boosting_time = 0.0;
        }
        vel.z += phys.gravity_z * TICK_TIME;
        pos += vel * TICK_TIME;
    }
    let speed = vel.length();
    if speed > MAX_SPEED {
        vel *= MAX_SPEED / speed;
    }
    (pos, vel, boost_amt)
}

#[derive(Clone, Copy)]
struct BoostCandidate {
    initial: bool,
    switches: [(usize, bool); 2],
    switch_count: usize,
    raw_cost: f32,
    score: f32,
}

impl BoostCandidate {
    fn fill(&self, buf: &mut [bool]) {
        for (t, slot) in buf.iter_mut().enumerate() {
            let mut val = self.initial;
            for &(k, next) in &self.switches[..self.switch_count] {
                if t >= k {
                    val = next;
                }
            }
            *slot = val;
        }
    }

    fn matches(&self, other: &[bool]) -> bool {
        for (t, &val) in other.iter().enumerate() {
            let mut mine = self.initial;
            for &(k, next) in &self.switches[..self.switch_count] {
                if t >= k {
                    mine = next;
                }
            }
            if mine != val {
                return false;
            }
        }
        true
    }
}

fn action_rose(
    now: &Option<crate::decode::NetworkValue<u8>>,
    prev: &Option<crate::decode::NetworkValue<u8>>,
    frame: FrameIndex,
) -> bool {
    now.as_ref()
        .is_some_and(|v| v.frame == frame && v.value % 2 == 1)
        && prev.as_ref().is_none_or(|v| v.value % 2 == 0)
}

impl<'a> Simulator<'a, '_> {
    /// Applies active airborne boost schedules at `sim_tick` unless the car is on the ground or driven by a
    /// non-jump-only ground schedule.
    pub(super) fn drive_air_boost_schedules(&mut self, sim_tick: u64) {
        self.air_boost_schedules.retain(|s| s.end_tick >= sim_tick);
        for i in 0..self.air_boost_schedules.len() {
            let schedule = self.air_boost_schedules[i];
            let slot = schedule.player.get();
            if self.arena.get_car_state(slot).is_on_ground()
                || self
                    .ground_schedules
                    .iter()
                    .any(|(p, s)| *p == schedule.player && !s.jump_only)
            {
                continue;
            }
            let mut controls = *self.arena.get_car_controls(slot);
            controls.boost = schedule.value_at(sim_tick);
            self.arena.set_car_controls(slot, controls);
        }
    }

    /// Applies active airborne throttle schedules at `sim_tick` unless the car is on the ground or driven by a
    /// non-jump-only ground schedule.
    pub(super) fn drive_air_throttle_schedules(&mut self, sim_tick: u64) {
        self.air_throttle_schedules
            .retain(|s| s.end_tick >= sim_tick);
        for i in 0..self.air_throttle_schedules.len() {
            let schedule = self.air_throttle_schedules[i];
            let slot = schedule.player.get();
            if self.arena.get_car_state(slot).is_on_ground()
                || self
                    .ground_schedules
                    .iter()
                    .any(|(p, s)| *p == schedule.player && !s.jump_only)
            {
                continue;
            }
            let mut controls = *self.arena.get_car_controls(slot);
            controls.throttle = schedule.value_at(sim_tick);
            self.arena.set_car_controls(slot, controls);
        }
    }

    /// Plans an airborne boost or throttle schedule for `player` from its update at `ctx.index` to its next
    /// body update. Uses only `self.ticks` and cached `last_control_shift` (never queries `self.inference`).
    pub(super) fn plan_air_boost_and_throttle(
        &mut self,
        ctx: &FrameContext,
        car: &NetworkCar,
        player: PlayerIndex,
    ) {
        let Some(ticks) = self.ticks else {
            return;
        };
        let slot = player.get();
        let now = self.arena.tick_count();
        let state = *self.arena.get_car_state(slot);
        let controls = *self.arena.get_car_controls(slot);
        if state.is_on_ground()
            || state.wheels_with_contact().iter().any(Option::is_some)
            || state.is_demoed
            || self.plans_dodge(player)
            || self
                .early_presses
                .iter()
                .any(|p| p.player == player && p.tick > now)
            || self
                .ground_schedules
                .iter()
                .any(|(p, s)| *p == player && s.end_tick > now && !s.jump_only)
        {
            return;
        }
        if state.is_flipping
            && state.flip_rel_torque == Vec3A::ZERO
            && state.flip_time < car_consts::flip::TORQUE_TIME
        {
            return;
        }
        let f = ctx.index.get();
        let frame = ctx.index;
        if car.body.position.as_ref().is_none_or(|p| p.frame != frame)
            || car
                .body
                .linear_velocity
                .as_ref()
                .is_none_or(|v| v.frame != frame)
            || car.body.rotation.as_ref().is_none_or(|r| r.frame != frame)
        {
            return;
        }

        let frames = &self.network.frames;
        let first_time = f64::from(self.first_time);
        let timeline =
            |idx: usize| ((f64::from(frames[idx].time) - first_time) * 120.0).round() as i64;
        let in_play = |idx: usize| {
            frames[idx]
                .game_state
                .as_ref()
                .is_some_and(|g| g.value == GameState::Active)
        };
        let withheld = |idx: usize| {
            self.options
                .withheld
                .as_ref()
                .is_some_and(|w| w.get(idx).copied().unwrap_or(false))
        };
        let same_car = |c: &&NetworkCar| c.life == car.life && c.player == car.player;
        let tick_before_no_infer = |c: &NetworkCar, idx: usize, gap: i64| -> i64 {
            ticks
                .cars
                .get(&(c.life, FrameIndex(idx as u32)))
                .copied()
                .or(ticks.car_median[idx])
                .map_or(gap / 2, i64::from)
                .min(gap.max(0))
        };

        let gap_a = if f == 0 {
            ctx.gap as i64
        } else {
            (timeline(f) - timeline(f - 1)).max(0)
        };
        let t_a = timeline(f) - tick_before_no_infer(car, f, gap_a);

        // Determine leading status from cached shift (zero extra `self.inference` calls).
        let shift = self.last_control_shift.get(&car.life).copied().unwrap_or(0);
        let is_leading = self
            .lead_votes
            .get(&car.life)
            .is_some_and(|&(lead, all)| 2 * lead > all)
            && shift >= LEAD_MIN_SHIFT;
        if is_leading && self.deferred_dodges.iter().any(|d| d.life == car.life) {
            return;
        }

        // Find next body update of this car.
        let mut end: Option<(usize, &NetworkCar, Vec3A, Vec3A, i64)> = None;
        let mut prev_car = car;
        let mut jump_released_in_span = false;
        for g in f + 1..=(f + MAX_FRAMES_AHEAD).min(frames.len() - 1) {
            if !in_play(g) || withheld(g) {
                return;
            }
            let Some(other) = frames[g].cars.iter().find(same_car) else {
                return;
            };
            let g_frame = FrameIndex(g as u32);
            if !is_leading {
                if action_rose(
                    &other.inputs.jump_active_raw,
                    &prev_car.inputs.jump_active_raw,
                    g_frame,
                ) || action_rose(
                    &other.inputs.double_jump_active_raw,
                    &prev_car.inputs.double_jump_active_raw,
                    g_frame,
                ) || action_rose(
                    &other.inputs.dodge_active_raw,
                    &prev_car.inputs.dodge_active_raw,
                    g_frame,
                ) {
                    return;
                }
                if other
                    .inputs
                    .jump_active_raw
                    .as_ref()
                    .is_some_and(|v| v.frame == g_frame && v.value % 2 == 0)
                {
                    jump_released_in_span = true;
                }
            }
            prev_car = other;
            if let (Some(p), Some(v), Some(_)) = (
                other.body.position.as_ref().filter(|x| x.frame == g_frame),
                other
                    .body
                    .linear_velocity
                    .as_ref()
                    .filter(|x| x.frame == g_frame),
                other.body.rotation.as_ref().filter(|x| x.frame == g_frame),
            ) {
                let gap_g = (timeline(g) - timeline(g - 1)).max(0);
                let t_b = timeline(g) - tick_before_no_infer(other, g, gap_g);
                end = Some((g, other, Vec3A::from(p.value), Vec3A::from(v.value), t_b));
                break;
            }
        }
        let Some((g, end_car, p_b, v_b, t_b)) = end else {
            return;
        };
        let total = t_b - t_a;
        if !(2..=MAX_SPAN_TICKS as i64).contains(&total) || p_b.z < MIN_END_Z {
            return;
        }
        let total = total as usize;

        // Abort if the car picked up a boost pad in the span (boost jumped upward).
        let end_boost_fresh = end_car
            .boost
            .as_ref()
            .filter(|b| b.frame.get() == g)
            .map(|b| b.value);
        if end_boost_fresh.is_some_and(|b| b > state.boost + 1.0) {
            return;
        }

        // Tick-based lookback so 30 fps and 120 fps replays inspect the same physical time window.
        let back_ticks = if is_leading { shift + 10 } else { 6 };
        let mut win_lo = f;
        while win_lo > 0
            && win_lo > f.saturating_sub(32)
            && timeline(win_lo - 1) >= t_a - back_ticks
        {
            if frames[win_lo - 1].cars.iter().any(|c| same_car(&c)) {
                win_lo -= 1;
            } else {
                break;
            }
        }
        let mut win_hi = if g + 1 < frames.len()
            && in_play(g + 1)
            && !withheld(g + 1)
            && frames[g + 1].cars.iter().any(|c| same_car(&c))
        {
            g + 1
        } else {
            g
        };
        if is_leading {
            let max_t = t_b - shift + 10;
            while win_hi > win_lo && timeline(win_hi) > max_t {
                win_hi -= 1;
            }
        }

        // Gather boost and throttle transitions in `win_lo..=win_hi`.
        let mut boost_transitions: u32 = 0;
        let mut prev_boost_raw: Option<u8> = None;
        let mut first_boost_on: Option<bool> = None;
        let mut last_boost_on: Option<bool> = None;
        let mut prev_win_car: Option<&NetworkCar> = None;
        let mut throttle_values: Vec<f32> = Vec::new();
        let mut min_thr = controls.throttle.clamp(-1.0, 1.0);
        let mut max_thr = min_thr;
        for idx in win_lo..=win_hi {
            let Some(other) = frames[idx].cars.iter().find(same_car) else {
                continue;
            };
            if is_leading {
                let idx_frame = FrameIndex(idx as u32);
                let eff_t = timeline(idx) + shift;
                if eff_t >= t_a - 4 && eff_t <= t_b + 4 {
                    if let Some(prev) = prev_win_car
                        && (action_rose(
                            &other.inputs.jump_active_raw,
                            &prev.inputs.jump_active_raw,
                            idx_frame,
                        ) || action_rose(
                            &other.inputs.double_jump_active_raw,
                            &prev.inputs.double_jump_active_raw,
                            idx_frame,
                        ) || action_rose(
                            &other.inputs.dodge_active_raw,
                            &prev.inputs.dodge_active_raw,
                            idx_frame,
                        ))
                    {
                        return;
                    }
                    if other
                        .inputs
                        .jump_active_raw
                        .as_ref()
                        .is_some_and(|v| v.frame == idx_frame && v.value % 2 == 0)
                    {
                        jump_released_in_span = true;
                    }
                }
                prev_win_car = Some(other);
            }
            let raw = other
                .inputs
                .boost_active_raw
                .as_ref()
                .map_or(0, |v| v.value);
            let on = raw % 2 == 1;
            if first_boost_on.is_none() {
                first_boost_on = Some(on);
            }
            last_boost_on = Some(on);
            if let Some(prev) = prev_boost_raw
                && raw != prev
            {
                let diff = u32::from(raw.wrapping_sub(prev));
                boost_transitions += if diff <= 6 { diff } else { 2 };
            }
            prev_boost_raw = Some(raw);

            let thr = network_controls(other).throttle.clamp(-1.0, 1.0);
            min_thr = min_thr.min(thr);
            max_thr = max_thr.max(thr);
            if throttle_values
                .last()
                .is_none_or(|&prev| (prev - thr).abs() > 1e-3)
            {
                throttle_values.push(thr);
            }
        }

        let same_frame_boost_at_g = !is_leading
            && end_car
                .inputs
                .boost_active_raw
                .as_ref()
                .is_some_and(|v| v.frame.get() == g);
        // For a jumping car, only time boost when the jump hold across the span is deterministic (either held
        // throughout a fast aerial or already released/capped), so an unknown release tick never confounds boost.
        let jump_held = if state.is_jumping {
            if state.jump_hold_broken || state.jump_ticks >= car_consts::jump::MAX_TICKS {
                false
            } else if controls.jump
                && !jump_released_in_span
                && !self.lead_releases.iter().any(|&(_, s)| s == slot)
            {
                true
            } else {
                return;
            }
        } else {
            false
        };
        let boost_evidence =
            state.boost > 0.0 && (boost_transitions > 0 || state.is_boosting != controls.boost);
        let throttle_evidence = !boost_evidence
            && !state.is_jumping
            && !state.is_flipping
            && !controls.boost
            && !state.is_boosting
            && (max_thr - min_thr) >= 0.25;

        if !boost_evidence && !throttle_evidence {
            return;
        }

        // Contacts or near-contacts are left to simulation-based fallback.
        if self.may_touch(slot, v_b, total as u64) {
            return;
        }

        // Reconstruct tick-start (forward, up) axes over the span using the active air schedule if present.
        let axes = self.span_axes(player, &state, &controls, now, total);
        let mutators = &self.arena.get_config().mutators;
        let phys = AirPhysics {
            gravity_z: mutators.gravity.z,
            boost_accel: mutators.boost_accel_ground,
            boost_used_per_sec: mutators.boost_used_per_second,
            jump_accel: mutators.jump_accel,
        };

        // Reconstruct the baseline boost & throttle tapes the simulator would run without a span schedule.
        let (base_boost, base_throttle) = self.baseline_air_tapes(
            frames,
            f,
            g,
            win_lo,
            t_a,
            total,
            car,
            &controls,
            is_leading,
            shift,
            &timeline,
            &tick_before_no_infer,
        );
        let air_start = AirStart::from_state(&state, jump_held);
        let (base_p, base_v, _) =
            sim_air_linear(air_start, &axes, &base_boost, &base_throttle, phys);
        let base_cost = (base_p - p_b).length() + 0.1 * (base_v - v_b).length();
        if !base_cost.is_finite() {
            return;
        }

        if boost_evidence {
            let mut cand_buf = vec![false; total];
            let mut best: Option<BoostCandidate> = None;
            let mut eval_candidate = |initial: bool, switches: [(usize, bool); 2], count: usize| {
                let mut cand = BoostCandidate {
                    initial,
                    switches,
                    switch_count: count,
                    raw_cost: f32::INFINITY,
                    score: f32::INFINITY,
                };
                cand.fill(&mut cand_buf);
                let (p1, v1, b1) =
                    sim_air_linear(air_start, &axes, &cand_buf, &base_throttle, phys);
                let raw_cost = (p1 - p_b).length() + 0.1 * (v1 - v_b).length();
                if !raw_cost.is_finite() {
                    return;
                }
                // Small parsimony bias prefers fewer switches; small boost tie-breaker pins switches at 2,300 UU/s.
                // Skip boost tie-break for leading cars because `end_car.boost` arrives `+shift` ticks ahead of `t_b`.
                let boost_tie = if is_leading {
                    0.0
                } else {
                    end_boost_fresh.map_or(0.0, |b| 0.01 * (b1 - b).abs())
                };
                let score = raw_cost + 0.02 * count as f32 + boost_tie;
                cand.raw_cost = raw_cost;
                cand.score = score;
                if best.is_none_or(|b| cand.score < b.score - 1e-4) {
                    best = Some(cand);
                }
            };

            // Always evaluate both constant patterns (0 switches).
            eval_candidate(false, [(0, false); 2], 0);
            eval_candidate(true, [(0, false); 2], 0);

            if boost_transitions >= 2 {
                // Both single-switch directions and brief pulses/gaps (2 switches).
                for init in [false, true] {
                    for k1 in 1..total {
                        eval_candidate(init, [(k1, !init), (0, false)], 1);
                    }
                    for k1 in 1..total {
                        for k2 in k1 + 1..total {
                            eval_candidate(init, [(k1, !init), (k2, init)], 2);
                        }
                    }
                }
            } else {
                // Single transition in window: test that direction (and start-state direction if different).
                let first_on = first_boost_on.unwrap_or(state.is_boosting);
                let last_on = last_boost_on.unwrap_or(controls.boost);
                let try_dir =
                    |from: bool,
                     to: bool,
                     eval: &mut dyn FnMut(bool, [(usize, bool); 2], usize)| {
                        if from != to {
                            for k in 1..total {
                                eval(from, [(k, to), (0, false)], 1);
                            }
                        }
                    };
                try_dir(first_on, last_on, &mut eval_candidate);
                if state.is_boosting != first_on || controls.boost != last_on {
                    try_dir(state.is_boosting, last_on, &mut eval_candidate);
                    try_dir(state.is_boosting, controls.boost, &mut eval_candidate);
                }
            }

            if let Some(best) = best
                && best.raw_cost < MAX_BOOST_COST
                && (best.raw_cost < base_cost - MIN_BOOST_GAIN
                    || (same_frame_boost_at_g && best.raw_cost <= base_cost + 0.01))
            {
                let mut switches = [(0u64, false); 2];
                for i in 0..best.switch_count {
                    switches[i] = (now + best.switches[i].0 as u64 + 1, best.switches[i].1);
                }
                if !best.matches(&base_boost) {
                    self.diagnostics.air_boost_switches += 1;
                }
                self.air_boost_schedules.push(AirBoostSchedule {
                    player,
                    end_tick: now + total as u64,
                    initial: best.initial,
                    switches,
                    switch_count: best.switch_count,
                });
            }
            return;
        }

        if throttle_evidence {
            // Test single-switch throttle schedules between observed throttle levels in the window.
            let mut pairs: Vec<(f32, f32)> = Vec::new();
            for pair in throttle_values.windows(2) {
                if (pair[1] - pair[0]).abs() >= 0.25 {
                    pairs.push((pair[0], pair[1]));
                }
            }
            if let (Some(&first), Some(&last)) = (throttle_values.first(), throttle_values.last())
                && (last - first).abs() >= 0.25
                && !pairs
                    .iter()
                    .any(|&(a, b)| (a - first).abs() < 1e-3 && (b - last).abs() < 1e-3)
            {
                pairs.push((first, last));
            }
            let c0 = controls.throttle.clamp(-1.0, 1.0);
            if let Some(&last) = throttle_values.last()
                && (last - c0).abs() >= 0.25
                && !pairs
                    .iter()
                    .any(|&(a, b)| (a - c0).abs() < 1e-3 && (b - last).abs() < 1e-3)
            {
                pairs.push((c0, last));
            }
            #[derive(Clone, Copy)]
            struct ThrottleCandidate {
                raw_cost: f32,
                initial: f32,
                switch: Option<(usize, f32)>,
                score: f32,
            }
            let mut cand_thr = vec![0.0f32; total];
            let mut best: Option<ThrottleCandidate> = None;
            let thr_start = AirStart {
                is_boosting: false,
                boosting_time: 0.0,
                ..air_start
            };
            for (t0, t1) in pairs {
                for k in 0..=total {
                    for (t, slot) in cand_thr.iter_mut().enumerate() {
                        *slot = if t < k { t0 } else { t1 };
                    }
                    let (p1, v1, _) =
                        sim_air_linear(thr_start, &axes, &base_boost, &cand_thr, phys);
                    let raw_cost = (p1 - p_b).length() + 0.1 * (v1 - v_b).length();
                    if !raw_cost.is_finite() {
                        continue;
                    }
                    let (initial, switch, sw_pen) = if k == 0 {
                        (t1, None, 0.0)
                    } else if k == total {
                        (t0, None, 0.0)
                    } else {
                        (t0, Some((k, t1)), 0.005)
                    };
                    let score = raw_cost + sw_pen;
                    if best.is_none_or(|b| score < b.score - 1e-4) {
                        best = Some(ThrottleCandidate {
                            raw_cost,
                            initial,
                            switch,
                            score,
                        });
                    }
                }
            }
            if let Some(best) = best
                && best.raw_cost < MAX_THROTTLE_COST
                && best.raw_cost < base_cost - MIN_THROTTLE_GAIN
            {
                self.diagnostics.air_throttle_switches += 1;
                self.air_throttle_schedules.push(AirThrottleSchedule {
                    player,
                    end_tick: now + total as u64,
                    initial: best.initial,
                    switch: best.switch.map(|(k, v)| (now + k as u64 + 1, v)),
                });
            }
        }
    }

    /// Per-tick `(forward, up)` axes over `now + 1 ..= now + total`, from the active air schedule if it covers
    /// the span, else from the car's current constant air controls. Uses flip torque dynamics when flipping.
    fn span_axes(
        &self,
        player: PlayerIndex,
        state: &rocketsim::CarState,
        controls: &rocketsim::CarControls,
        now: u64,
        total: usize,
    ) -> Vec<(Vec3A, Vec3A)> {
        let mut segs: Vec<(AirControls, u32)> = Vec::new();
        if let Some(schedule) = self
            .air_schedules
            .iter()
            .rev()
            .find(|s| s.player == player && s.end_tick >= now + total as u64)
            && !schedule.entries.is_empty()
        {
            let mut covered = 0u64;
            let total_u64 = total as u64;
            for (i, &(start_tick, air)) in schedule.entries.iter().enumerate() {
                if covered >= total_u64 {
                    break;
                }
                let next_tick = schedule
                    .entries
                    .get(i + 1)
                    .map_or(now + total_u64 + 1, |e| e.0);
                let seg_lo = start_tick.max(now + 1 + covered);
                let seg_hi = next_tick.min(now + total_u64 + 1);
                if seg_hi > seg_lo {
                    let n = (seg_hi - seg_lo) as u32;
                    segs.push((air, n));
                    covered += u64::from(n);
                }
            }
            if covered != total_u64 {
                segs.clear();
            }
        }
        if segs.is_empty() {
            segs.push((
                AirControls {
                    pitch: controls.pitch,
                    yaw: controls.yaw,
                    roll: controls.roll,
                },
                total as u32,
            ));
        }
        if state.is_flipping {
            air::fly_flip_axes(
                state.phys.rot_mat,
                state.phys.ang_vel,
                &segs,
                air::FlipKinematics {
                    is_flipping: state.is_flipping,
                    has_flipped: state.has_flipped,
                    flip_time: state.flip_time,
                    flip_rel_torque: state.flip_rel_torque,
                },
            )
        } else {
            let lock =
                air::state_pitch_lock_ticks(state.flip_time, state.is_flipping, state.has_flipped);
            air::fly_locked_axes(state.phys.rot_mat, state.phys.ang_vel, &segs, lock)
        }
    }

    /// Reconstructs the boost and throttle tape the simulator would run across `[t_a, t_b)` without a span
    /// schedule (intermediate non-body updates for normal cars; shifted `advance_to` switches for leading cars).
    #[allow(clippy::too_many_arguments)]
    fn baseline_air_tapes(
        &self,
        frames: &[NetworkFrame],
        f: usize,
        g: usize,
        win_lo: usize,
        t_a: i64,
        total: usize,
        car: &NetworkCar,
        controls: &rocketsim::CarControls,
        is_leading: bool,
        shift: i64,
        timeline: &impl Fn(usize) -> i64,
        tick_before: &impl Fn(&NetworkCar, usize, i64) -> i64,
    ) -> (Vec<bool>, Vec<f32>) {
        let same_car = |c: &&NetworkCar| c.life == car.life && c.player == car.player;
        let mut boost = vec![controls.boost; total];
        let mut throttle = vec![controls.throttle; total];
        if is_leading {
            let mut switches: Vec<(i64, bool, f32)> = Vec::new();
            let hi = (g + 4).min(frames.len() - 1);
            for m in win_lo..=hi {
                let Some(other) = frames[m].cars.iter().find(same_car) else {
                    continue;
                };
                let spacing = if m == 0 {
                    4
                } else {
                    timeline(m) - timeline(m - 1)
                };
                let at = timeline(m) - 2 - spacing / 2 + shift - t_a;
                if at > 0 && (at as usize) < total {
                    let next = network_controls(other);
                    switches.push((at, next.boost, next.throttle));
                }
            }
            switches.sort_by_key(|s| s.0);
            for (at, b, thr) in switches {
                let start = at as usize;
                for t in start..total {
                    boost[t] = b;
                    throttle[t] = thr;
                }
            }
        } else {
            for m in f + 1..g {
                let Some(other) = frames[m].cars.iter().find(same_car) else {
                    continue;
                };
                let gap_m = (timeline(m) - timeline(m - 1)).max(0);
                let at = timeline(m) - tick_before(other, m, gap_m) - t_a;
                if at > 0 && (at as usize) < total {
                    let next = network_controls(other);
                    for t in at as usize..total {
                        boost[t] = next.boost;
                        throttle[t] = next.throttle;
                    }
                }
            }
        }
        (boost, throttle)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Mat3A;
    use rocketsim::{Arena, ArenaConfig, BallState, CarControls, CarState, GameMode, Team};

    /// `sim_air_linear` matches RocketSim's airborne boost, latch, throttle, gravity and speed limit.
    #[test]
    fn sim_air_linear_matches_rocketsim_boost_and_latch() {
        let mut config = ArenaConfig::new(GameMode::TheVoid);
        config.rng_seed = Some(0);
        let mut arena = Arena::new_with_config(config);
        arena.add_car(Team::Blue, crate::hitbox::Hitbox::Octane.config());
        let mut ball = BallState::default();
        ball.phys.pos = Vec3A::new(0.0, 0.0, 1800.0);
        arena.set_ball_state(ball);

        let mut start = CarState::default();
        start.phys.pos = Vec3A::new(0.0, 0.0, 600.0);
        start.phys.vel = Vec3A::new(800.0, 200.0, 300.0);
        start.phys.rot_mat = Mat3A::from_rotation_y(-0.4) * Mat3A::from_rotation_z(0.5);
        start.phys.ang_vel = Vec3A::new(0.5, -1.0, 1.5);
        start.flip_time = 1.0;
        start.boost = 35.0;
        arena.seed_car_state(0, start);

        let air = AirControls {
            pitch: 0.4,
            yaw: -0.3,
            roll: 0.8,
        };
        let total = 16usize;
        // Turn boost on at tick 2, off at tick 6 (within the 0.1 s = 12-tick latch, so RocketSim keeps boosting).
        let boosts: Vec<bool> = (0..total).map(|t| (2..6).contains(&t)).collect();
        let throttles = vec![0.0f32; total];
        let axes = air::fly_locked_axes(
            start.phys.rot_mat,
            start.phys.ang_vel,
            &[(air, total as u32)],
            air::pitch_lock_ticks(start.flip_time),
        );
        for i in 0..total {
            arena.set_car_controls(
                0,
                CarControls {
                    pitch: air.pitch,
                    yaw: air.yaw,
                    roll: air.roll,
                    boost: boosts[i],
                    throttle: throttles[i],
                    ..CarControls::default()
                },
            );
            arena.step_tick();
        }
        let rs = *arena.get_car_state(0);
        let mutators = &arena.get_config().mutators;
        let phys = AirPhysics {
            gravity_z: mutators.gravity.z,
            boost_accel: mutators.boost_accel_ground,
            boost_used_per_sec: mutators.boost_used_per_second,
            jump_accel: mutators.jump_accel,
        };
        let (pos, vel, boost) = sim_air_linear(
            AirStart::from_state(&start, false),
            &axes,
            &boosts,
            &throttles,
            phys,
        );
        assert!(
            (pos - rs.phys.pos).length() < 0.25,
            "pos err={}",
            (pos - rs.phys.pos).length()
        );
        assert!(
            (vel - rs.phys.vel).length() < 1.0,
            "vel err={}",
            (vel - rs.phys.vel).length()
        );
        assert!(
            (boost - rs.boost).abs() < 0.05,
            "boost err={}",
            (boost - rs.boost).abs()
        );
    }

    /// `sim_air_linear` + `fly_flip_axes` match RocketSim on both a fast aerial (`is_jumping` hitting the 24-tick
    /// cap) and a boosting cancelled flip (`is_flipping` + `flip_zdamp`).
    #[test]
    fn sim_air_linear_matches_rocketsim_fast_aerial_and_flip() {
        let mut config = ArenaConfig::new(GameMode::TheVoid);
        config.rng_seed = Some(0);
        let mut arena = Arena::new_with_config(config);
        arena.add_car(Team::Blue, crate::hitbox::Hitbox::Octane.config());
        let mut ball = BallState::default();
        ball.phys.pos = Vec3A::new(0.0, 0.0, 1800.0);
        arena.set_ball_state(ball);
        let mutators = arena.get_config().mutators;
        let phys = AirPhysics {
            gravity_z: mutators.gravity.z,
            boost_accel: mutators.boost_accel_ground,
            boost_used_per_sec: mutators.boost_used_per_second,
            jump_accel: mutators.jump_accel,
        };

        // Case 1: fast aerial holding jump across the 24-tick cap while starting boost mid-span.
        let mut fast = CarState::default();
        fast.phys.pos = Vec3A::new(0.0, 0.0, 180.0);
        fast.phys.vel = Vec3A::new(700.0, 0.0, 320.0);
        fast.phys.rot_mat = Mat3A::from_rotation_y(-0.35);
        fast.phys.ang_vel = Vec3A::new(0.0, -2.0, 0.0);
        fast.has_jumped = true;
        fast.is_jumping = true;
        fast.jump_ticks = 16;
        fast.flip_time = 1.0;
        fast.boost = 50.0;
        fast.controls.jump = true;
        arena.seed_car_state(0, fast);
        let air = AirControls {
            pitch: 0.7,
            yaw: 0.0,
            roll: 0.2,
        };
        let total = 12usize;
        let boosts: Vec<bool> = (0..total).map(|t| t >= 3).collect();
        let throttles = vec![1.0f32; total];
        let axes = air::fly_locked_axes(
            fast.phys.rot_mat,
            fast.phys.ang_vel,
            &[(air, total as u32)],
            0,
        );
        for i in 0..total {
            arena.set_car_controls(
                0,
                CarControls {
                    pitch: air.pitch,
                    yaw: air.yaw,
                    roll: air.roll,
                    jump: true,
                    boost: boosts[i],
                    throttle: throttles[i],
                    ..CarControls::default()
                },
            );
            arena.step_tick();
        }
        let rs_fast = *arena.get_car_state(0);
        let (p_fast, v_fast, b_fast) = sim_air_linear(
            AirStart::from_state(&fast, true),
            &axes,
            &boosts,
            &throttles,
            phys,
        );
        assert!(
            (p_fast - rs_fast.phys.pos).length() < 0.25,
            "fast aerial pos err={}",
            (p_fast - rs_fast.phys.pos).length()
        );
        assert!(
            (v_fast - rs_fast.phys.vel).length() < 1.0,
            "fast aerial vel err={}",
            (v_fast - rs_fast.phys.vel).length()
        );
        assert!((b_fast - rs_fast.boost).abs() < 0.05);

        // Case 2: boosting during a partially-cancelled diagonal flip spanning Z-damping (`0.15..0.21 s`).
        let mut flip = CarState::default();
        flip.phys.pos = Vec3A::new(0.0, 0.0, 400.0);
        flip.phys.vel = Vec3A::new(900.0, -100.0, 200.0);
        flip.phys.rot_mat = Mat3A::from_rotation_z(0.3);
        flip.phys.ang_vel = Vec3A::new(1.0, 3.0, -0.5);
        flip.has_jumped = true;
        flip.has_flipped = true;
        flip.is_flipping = true;
        flip.flip_time = 0.12;
        flip.flip_rel_torque = Vec3A::new(-0.5, 0.866, 0.0);
        flip.boost = 40.0;
        arena.seed_car_state(0, flip);
        arena.refresh_car_contacts(0);
        let flip_air = AirControls {
            pitch: 0.6,
            yaw: -0.3,
            roll: 0.5,
        };
        let flip_boosts: Vec<bool> = (0..total).map(|t| t < 7).collect();
        let flip_axes = air::fly_flip_axes(
            flip.phys.rot_mat,
            flip.phys.ang_vel,
            &[(flip_air, total as u32)],
            air::FlipKinematics {
                is_flipping: flip.is_flipping,
                has_flipped: flip.has_flipped,
                flip_time: flip.flip_time,
                flip_rel_torque: flip.flip_rel_torque,
            },
        );
        for i in 0..total {
            arena.set_car_controls(
                0,
                CarControls {
                    pitch: flip_air.pitch,
                    yaw: flip_air.yaw,
                    roll: flip_air.roll,
                    boost: flip_boosts[i],
                    throttle: throttles[i],
                    ..CarControls::default()
                },
            );
            arena.step_tick();
        }
        let rs_flip = *arena.get_car_state(0);
        let (p_flip, v_flip, b_flip) = sim_air_linear(
            AirStart::from_state(&flip, false),
            &flip_axes,
            &flip_boosts,
            &throttles,
            phys,
        );
        assert!(
            (p_flip - rs_flip.phys.pos).length() < 0.5,
            "flip pos err={}",
            (p_flip - rs_flip.phys.pos).length()
        );
        assert!(
            (v_flip - rs_flip.phys.vel).length() < 1.5,
            "flip vel err={}",
            (v_flip - rs_flip.phys.vel).length()
        );
        assert!((b_flip - rs_flip.boost).abs() < 0.05);
    }
}
