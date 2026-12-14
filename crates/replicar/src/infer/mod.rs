//! The inference: offline choices supplied where the simulator asks (docs/v2-plan.md, §4.2).

mod air_schedule;
mod fits;
pub mod recorded;

use std::collections::{HashMap, HashSet};

use glam::Vec3A;
use replicar_format::{AirControlSource, FrameIndex};
use rocketsim::{BallState, CarControls, CarState};

pub use air_schedule::{AirSchedule, AirScheduleQuery};
pub use fits::{DodgePlan, GroundSchedule};

use crate::air::{self, AirControls};
use crate::decode::{CarLife, GameState, NetworkCar, NetworkFrame, NetworkReplay, PlayerKey};
use crate::hitbox::Hitbox;
use crate::update_ticks::{UpdateTicks, Withheld, quaternion};
use fits::{FitContext, ScratchArenas};

const AIR_MIN_Z: f32 = 50.0;
const MEDIAN_MIN_SHIFT: i64 = -8;
const MAX_ANGULAR_SPEED: f32 = 5.5;

#[inline]
pub(super) fn frame_tick(frames: &[NetworkFrame], frame: usize) -> i64 {
    let first = f64::from(frames.first().map_or(0.0, |f| f.time));
    ((f64::from(frames[frame].time) - first) * 120.0).round() as i64
}

#[inline]
pub(super) fn frame_in_play(frames: &[NetworkFrame], frame: usize) -> bool {
    frames[frame]
        .game_state
        .as_ref()
        .is_some_and(|s| s.value == GameState::Active)
}

#[inline]
pub(super) fn same_car(car: &NetworkCar) -> impl Fn(&&NetworkCar) -> bool + '_ {
    move |c: &&NetworkCar| c.life == car.life && c.player == car.player
}

#[inline]
pub(super) fn clamp_omega(mut omega: Vec3A) -> Vec3A {
    let speed = omega.length();
    if speed > MAX_ANGULAR_SPEED {
        omega *= MAX_ANGULAR_SPEED / speed;
    }
    omega
}

/// A pending dodge press, as the simulator holds it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PressInFlight {
    pub start_tick: u64,
    pub pitch: f32,
    pub yaw: f32,
}

/// What the simulator knows when it asks about a car's update.
pub struct FitQuery<'q> {
    pub index: usize,
    pub car: &'q NetworkCar,
    pub state: &'q CarState,
    pub controls: &'q CarControls,
    pub ticks_before: u64,
    pub now: u64,
    pub ball: BallState,
    pub hitbox: Hitbox,
    pub in_play: bool,
    pub new_life: bool,
}

/// A ground schedule, and the dodge that follows a fitted ground jump.
#[derive(Debug, Clone, PartialEq)]
pub struct GroundChoice {
    pub schedule: GroundSchedule,
    pub dodge: Option<DodgePlan>,
}

/// What the simulator asks.
pub trait Inference {
    fn air_controls(
        &mut self,
        index: usize,
        car: &NetworkCar,
        controls: &CarControls,
    ) -> Option<(AirControls, AirControlSource)>;
    fn flip_pitch(&mut self, query: &FitQuery, airborne: bool, pressing: bool) -> Option<f32>;
    fn dodge_start(&mut self, query: &FitQuery) -> Option<DodgePlan>;
    fn air_schedule(
        &mut self,
        query: &AirScheduleQuery,
        press: Option<PressInFlight>,
    ) -> Option<(AirSchedule, i32)>;
    fn ground_schedule(&mut self, query: &FitQuery, dodge_pending: bool) -> Option<GroundChoice>;
    fn ticks_override(&self, life: CarLife, index: usize) -> Option<u64>;
    fn dodge_handled(&self, life: CarLife, index: usize) -> bool;
    fn control_shift(&self, life: CarLife) -> Option<i64>;
}

/// What the inference counted.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize)]
pub struct InferenceDiagnostics {
    pub air_schedules_planned: usize,
    pub air_schedules_refused: usize,
    pub dodge_starts_fitted: usize,
}

/// Which inferences `FittedInference` makes.
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct InferenceOptions {
    pub air_lookahead: bool,
    pub air_schedules: bool,
    pub input_fits: bool,
    pub fit_on_next_update: bool,
    pub flip_cancel_holdout: bool,
    pub dodge_first_update_tick: bool,
    pub seed: u64,
}

impl Default for InferenceOptions {
    fn default() -> Self {
        Self {
            air_lookahead: true,
            air_schedules: true,
            input_fits: true,
            fit_on_next_update: true,
            flip_cancel_holdout: false,
            dodge_first_update_tick: true,
            seed: 0,
        }
    }
}

/// The inference that computes its answers.
pub struct FittedInference<'a> {
    network: &'a NetworkReplay,
    ticks: Option<&'a UpdateTicks>,
    options: InferenceOptions,
    withheld: Withheld<'a>,
    scratch: ScratchArenas,
    flip_cancels: HashMap<(CarLife, usize), Option<f32>>,
    last_cancel: HashMap<CarLife, f32>,
    shifts: HashMap<CarLife, Vec<i64>>,
    player_shifts: HashMap<PlayerKey, Vec<i64>>,
    life_player: HashMap<CarLife, PlayerKey>,
    handled: HashSet<(CarLife, usize)>,
    overrides: HashMap<(CarLife, usize), u64>,
    pub diagnostics: InferenceDiagnostics,
}

impl<'a> FittedInference<'a> {
    #[must_use]
    pub fn new(
        network: &'a NetworkReplay,
        ticks: Option<&'a UpdateTicks>,
        options: InferenceOptions,
        withheld: Withheld<'a>,
    ) -> Self {
        let mut life_player = HashMap::new();
        for f in &network.frames {
            for c in &f.cars {
                if let Some(pk) = &c.player {
                    life_player.entry(c.life).or_insert_with(|| pk.clone());
                }
            }
        }
        let player_shifts = if options.input_fits {
            seed_leading_player_shifts(network, ticks, withheld, &life_player)
        } else {
            HashMap::new()
        };
        Self {
            network,
            ticks,
            options,
            withheld,
            scratch: ScratchArenas::new(options.seed),
            flip_cancels: HashMap::new(),
            last_cancel: HashMap::new(),
            shifts: HashMap::new(),
            player_shifts,
            life_player,
            handled: HashSet::new(),
            overrides: HashMap::new(),
            diagnostics: InferenceDiagnostics::default(),
        }
    }

    fn fit_context(&self) -> FitContext<'a> {
        FitContext {
            frames: &self.network.frames,
            ticks: self.ticks,
            withheld: self.withheld,
            fit_on_next_update: self.options.fit_on_next_update,
            flip_cancel_holdout: self.options.flip_cancel_holdout,
            dodge_first_update_tick: self.options.dodge_first_update_tick,
        }
    }

    fn record_dodge(
        &mut self,
        life: CarLife,
        plan: &DodgePlan,
        first_update: Option<(usize, u64)>,
    ) {
        self.handled.insert((life, plan.activation_frame));
        if let Some((f, t)) = first_update {
            self.overrides.insert((life, f), t);
        }
        self.last_cancel.insert(life, plan.cancel);
        self.diagnostics.dodge_starts_fitted += 1;
    }
}

fn is_lead_takeoff(ctx: FitContext, q: &FitQuery, car_shift: Option<i64>) -> bool {
    if !(car_shift.is_some_and(|s| s >= 6)
        && q.state.is_on_ground()
        && !q.state.has_jumped
        && !q.state.is_jumping)
    {
        return false;
    }
    let (up, t0, same) = (
        q.state.phys.rot_mat.z_axis,
        ctx.timeline(q.index),
        same_car(q.car),
    );
    for g in q.index + 1..ctx.frames.len() {
        if ctx.timeline(g) - t0 > 48 {
            break;
        }
        let Some(other) = ctx.car_at(g, &same) else {
            break;
        };
        if let Some(v) = other
            .body
            .linear_velocity
            .as_ref()
            .filter(|v| v.frame.get() == g)
        {
            return Vec3A::from(v.value).dot(up) > 150.0;
        }
    }
    false
}

impl Inference for FittedInference<'_> {
    fn air_controls(
        &mut self,
        index: usize,
        car: &NetworkCar,
        controls: &CarControls,
    ) -> Option<(AirControls, AirControlSource)> {
        let frames = &self.network.frames;
        if self.options.air_lookahead
            && let Some(s) = air::lookahead_controls(frames, index, car, AIR_MIN_Z, self.withheld)
        {
            return Some((s, AirControlSource::Lookahead));
        }
        let (s, lag) = air::past_controls(frames, index, car, AIR_MIN_Z)?;
        let keep = |axis: usize, v: f32| v * air::persistence(axis, lag, v.abs());
        let (yaw, roll) = if car.inputs.steer.is_none() {
            (keep(1, s.yaw), keep(2, s.roll))
        } else if controls.handbrake {
            (keep(1, s.yaw), controls.steer)
        } else {
            (controls.steer, keep(2, s.roll))
        };
        Some((
            AirControls {
                pitch: keep(0, s.pitch),
                yaw,
                roll,
            },
            AirControlSource::Persisted,
        ))
    }

    fn flip_pitch(&mut self, query: &FitQuery, airborne: bool, pressing: bool) -> Option<f32> {
        if !self.options.input_fits {
            return None;
        }
        let FitQuery {
            index, car, state, ..
        } = *query;
        let life = car.life;
        if !(airborne && !pressing && state.is_flipping && state.flip_rel_torque.y != 0.0) {
            if !state.is_flipping {
                self.last_cancel.remove(&life);
            }
            return None;
        }
        let sign = state.flip_rel_torque.y.signum();
        let mut cancel = self.last_cancel.get(&life).copied().unwrap_or(0.0);
        if let Some(uf) = car
            .body
            .angular_velocity_raw
            .as_ref()
            .map(|v| v.frame.get())
        {
            let key = (life, uf);
            if !self.flip_cancels.contains_key(&key) && uf == index {
                let mut base = *query.controls;
                if query.controls.handbrake {
                    base.roll = query.controls.steer;
                } else {
                    base.yaw = query.controls.steer;
                }
                let ctx = self.fit_context();
                let sc = self.scratch.flip_active(query.hitbox, query.ball);
                let fitted = (query.in_play && !query.new_life)
                    .then(|| fits::fit_flip_cancel(ctx, query, &base, sc))
                    .flatten();
                self.flip_cancels.insert(key, fitted);
            }
            if let Some(Some(fitted)) = self.flip_cancels.get(&key) {
                cancel = *fitted;
                self.last_cancel.insert(life, cancel);
            }
        }
        Some(cancel * sign)
    }

    fn dodge_start(&mut self, query: &FitQuery) -> Option<DodgePlan> {
        if !self.options.input_fits {
            return None;
        }
        let (ctx, shift) = (self.fit_context(), self.control_shift(query.car.life));
        let sc = self.scratch.flip_active(query.hitbox, query.ball);
        let plan = fits::fit_dodge_start(ctx, query, sc, shift)?;
        self.record_dodge(query.car.life, &plan, plan.first_update);
        Some(plan)
    }

    fn air_schedule(
        &mut self,
        q: &AirScheduleQuery,
        press: Option<PressInFlight>,
    ) -> Option<(AirSchedule, i32)> {
        if !self.options.air_schedules {
            return None;
        }
        let fp = self.options.input_fits && (q.state.is_flipping || press.is_some());
        let sc = fp.then(|| self.scratch.flip_slot(q.hitbox));
        let planned = self.ticks.and_then(|t| {
            air_schedule::plan(
                &self.network.frames,
                t,
                &self.overrides,
                self.withheld,
                q,
                press,
                sc,
            )
        });
        if planned.is_some() {
            self.diagnostics.air_schedules_planned += 1;
        } else if !q.state.is_on_ground() {
            self.diagnostics.air_schedules_refused += 1;
        }
        planned
    }

    fn ground_schedule(&mut self, query: &FitQuery, dodge_pending: bool) -> Option<GroundChoice> {
        if !self.options.input_fits {
            return None;
        }
        let (ctx, life) = (self.fit_context(), query.car.life);
        let car_shift = self.control_shift(life);
        let flip = if dodge_pending {
            None
        } else {
            let (sc, bp) = self.scratch.ground_slot(query.hitbox);
            fits::fit_ground_flip(ctx, query, sc, bp, car_shift)
        };
        if let Some(flip) = flip {
            if let Some(plan) = &flip.dodge {
                self.record_dodge(life, plan, None);
            }
            if let Some((f, t)) = flip.first_update {
                self.overrides.insert((life, f), t);
            }
            return Some(GroundChoice {
                schedule: flip.schedule,
                dodge: flip.dodge,
            });
        }
        let timing = if is_lead_takeoff(ctx, query, car_shift) {
            None
        } else {
            let (sc, bp) = self.scratch.ground_slot(query.hitbox);
            fits::fit_ground_timing(ctx, query, sc, bp, car_shift)
        };
        if let Some(shift) = timing.as_ref().and_then(|s| s.shift) {
            let clamped = shift.max(MEDIAN_MIN_SHIFT);
            self.shifts.entry(life).or_default().push(clamped);
            if let Some(pk) = self.life_player.get(&life) {
                self.player_shifts
                    .entry(pk.clone())
                    .or_default()
                    .push(clamped);
            }
        }
        if let Some(schedule) = timing {
            return Some(GroundChoice {
                schedule,
                dodge: None,
            });
        }
        let (sc, bp) = self.scratch.ground_slot(query.hitbox);
        let mut schedule = fits::fit_jump_timing(ctx, query, sc, bp, !dodge_pending, car_shift)?;
        schedule.jump_only &= self.control_shift(life).is_some();
        Some(GroundChoice {
            schedule,
            dodge: None,
        })
    }

    fn ticks_override(&self, life: CarLife, index: usize) -> Option<u64> {
        self.overrides.get(&(life, index)).copied()
    }

    fn dodge_handled(&self, life: CarLife, index: usize) -> bool {
        self.handled.contains(&(life, index))
    }

    fn control_shift(&self, life: CarLife) -> Option<i64> {
        let hist = self
            .shifts
            .get(&life)
            .filter(|v| v.len() >= 5)
            .or_else(|| {
                self.life_player
                    .get(&life)
                    .and_then(|pk| self.player_shifts.get(pk))
                    .filter(|v| v.len() >= 5)
            })?;
        let mut recent = hist[hist.len().saturating_sub(15)..].to_vec();
        recent.sort_unstable();
        let med = recent[recent.len() / 2];
        (med != 0).then_some(med)
    }
}

fn seed_leading_player_shifts(
    network: &NetworkReplay,
    ticks: Option<&UpdateTicks>,
    withheld: Withheld<'_>,
    life_player: &HashMap<CarLife, PlayerKey>,
) -> HashMap<PlayerKey, Vec<i64>> {
    const MIN_SAMPLES: usize = 4;
    const LEAD_MIN_SHIFT: i64 = 6;
    const MIN_Q25_SHIFT: i64 = 4;
    let Some(ticks) = ticks else {
        return HashMap::new();
    };
    let frames = &network.frames;
    if ticks.lag_free || frames.len() < 2 {
        return HashMap::new();
    }
    let (mut prev_jraw, mut last_gnd) = (
        HashMap::<CarLife, u8>::new(),
        HashMap::<CarLife, (i64, f32)>::new(),
    );
    let (mut presses, mut takeoffs) = (
        HashMap::<(CarLife, u32), Vec<i64>>::new(),
        HashMap::<(CarLife, u32), Vec<i64>>::new(),
    );
    let (mut run_id, mut in_run) = (0u32, false);

    for f in 0..frames.len() {
        if withheld.contains(f) || !frame_in_play(frames, f) {
            if in_run {
                run_id = run_id.wrapping_add(1);
                in_run = false;
            }
            last_gnd.clear();
            prev_jraw.clear();
            continue;
        }
        in_run = true;
        let tf = frame_tick(frames, f);
        let spacing = if f == 0 {
            4
        } else {
            (tf - frame_tick(frames, f - 1)).max(0)
        };
        let change_tick = tf - 2 - spacing / 2;
        let fi = FrameIndex(f as u32);

        for car in &frames[f].cars {
            if !life_player.contains_key(&car.life) {
                continue;
            }
            if let Some(raw) = car
                .inputs
                .jump_active_raw
                .as_ref()
                .filter(|r| r.frame == fi)
            {
                let prev = prev_jraw.insert(car.life, raw.value);
                if raw.value % 2 == 1 && prev.is_some_and(|p| p % 2 == 0) {
                    presses
                        .entry((car.life, run_id))
                        .or_default()
                        .push(change_tick);
                }
            }
            let b = &car.body;
            if let (Some(pos), Some(vel), Some(rot)) = (
                b.position.as_ref().filter(|p| p.frame == fi),
                b.linear_velocity.as_ref().filter(|v| v.frame == fi),
                b.rotation.as_ref().filter(|r| r.frame == fi),
            ) {
                let Some(q) = quaternion(rot.value) else {
                    continue;
                };
                let up_z = (q * Vec3A::Z).z;
                let before = ticks
                    .cars
                    .get(&(car.life, fi))
                    .copied()
                    .or(ticks.car_median[f])
                    .map_or(spacing / 2, i64::from)
                    .min(spacing);
                let (stick, vz) = (tf - before, vel.value[2]);
                if pos.value[2] < 40.0 && vz.abs() < 60.0 && up_z > 0.9 {
                    last_gnd.insert(car.life, (stick, vz));
                } else if let Some((tp, pvz)) = last_gnd.remove(&car.life) {
                    let (dt, dvz) = (stick - tp, vz - pvz);
                    if dt > 0 && dt <= 14 && dvz >= 240.0 && vz <= 550.0 {
                        let ta = ((dvz - 291.7) / 6.74).clamp(0.0, (dt - 1) as f32).round() as i64;
                        takeoffs
                            .entry((car.life, run_id))
                            .or_default()
                            .push((stick - ta).clamp(tp + 1, stick));
                    }
                }
            }
        }
    }

    for lp in presses.values_mut() {
        lp.sort_unstable();
    }
    let mut samples: HashMap<PlayerKey, Vec<i64>> = HashMap::new();
    for ((life, rid), to_list) in takeoffs {
        let (Some(pk), Some(lp)) = (life_player.get(&life), presses.get(&(life, rid))) else {
            continue;
        };
        for tt in to_list {
            let (s, e) = (
                lp.partition_point(|&pt| pt < tt - 36),
                lp.partition_point(|&pt| pt <= tt + 8),
            );
            if e == s + 1 {
                samples.entry(pk.clone()).or_default().push(tt - lp[s]);
            }
        }
    }
    let mut seeded = HashMap::new();
    for (pk, mut vals) in samples {
        if vals.len() >= MIN_SAMPLES {
            vals.sort_unstable();
            let med = vals[vals.len() / 2];
            if med >= LEAD_MIN_SHIFT && vals[vals.len() / 4] >= MIN_Q25_SHIFT {
                seeded.insert(pk, vec![med; 5]);
            }
        }
    }
    seeded
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode::{ActorId, NetworkBody, NetworkInputs};
    use crate::testkit::{frame, replay, sent};

    fn mkc(l: CarLife, p: &PlayerKey, f: u32, zv: (f32, f32), j: Option<u8>) -> NetworkCar {
        NetworkCar {
            life: l,
            player: Some(p.clone()),
            player_link_active: true,
            team: None,
            body_product_id: None,
            body: NetworkBody {
                position: Some(sent([0.0, 0.0, zv.0], f)),
                rotation: Some(sent([0.0, 0.0, 0.0, 1.0], f)),
                linear_velocity: Some(sent([0.0, 0.0, zv.1], f)),
                ..NetworkBody::default()
            },
            boost: None,
            boost_raw: None,
            inputs: NetworkInputs {
                jump_active_raw: j.map(|v| sent(v, f)),
                ..NetworkInputs::default()
            },
            spawn_pose: None,
        }
    }

    #[test]
    fn seed_leading_player_shifts_detects_remote_and_skips_local_and_lag_free() {
        let l = |id| CarLife {
            actor: ActorId(id),
            created: FrameIndex(0),
        };
        let (rl, ll) = (l(1), l(2));
        let (rpk, lpk) = (PlayerKey("remote".into()), PlayerKey("local".into()));
        let lp = HashMap::from([(rl, rpk.clone()), (ll, lpk.clone())]);
        let frames: Vec<_> = (0u32..220)
            .map(|f| {
                let mut nf = frame(f, (4 * f) as f32 / 120.0, 4.0 / 120.0);
                let j = |k| Some((f / 40 * 2 + k) as u8);
                let (rj, rz, rvz) = match f % 40 {
                    10 => (j(1), 17.0, 0.0),
                    14 => (None, 30.0, 305.0),
                    16 => (j(2), 60.0, 200.0),
                    _ => (None, 17.0, 0.0),
                };
                let (lj, lz, lvz) = match f % 40 {
                    14 => (j(1), 30.0, 305.0),
                    16 => (j(2), 60.0, 200.0),
                    _ => (None, 17.0, 0.0),
                };
                let j0 = |x| if f == 0 { Some(0) } else { x };
                nf.cars.push(mkc(rl, &rpk, f, (rz, rvz), j0(rj)));
                nf.cars.push(mkc(ll, &lpk, f, (lz, lvz), j0(lj)));
                nf
            })
            .collect();
        let net = replay(frames);
        let n = net.frames.len();
        let mut t = UpdateTicks {
            ball: vec![None; n],
            ball_run_of: vec![None; n],
            car_median: vec![Some(2); n],
            ..UpdateTicks::default()
        };
        let s = seed_leading_player_shifts(&net, Some(&t), Withheld::default(), &lp);
        assert!(
            s.get(&rpk)
                .is_some_and(|v| v.len() == 5 && (14..=18).contains(&v[0]))
                && !s.contains_key(&lpk)
        );
        t.lag_free = true;
        assert!(seed_leading_player_shifts(&net, Some(&t), Withheld::default(), &lp).is_empty());
        t.lag_free = false;
        let all_w = vec![true; n];
        assert!(seed_leading_player_shifts(&net, Some(&t), Withheld(Some(&all_w)), &lp).is_empty());
    }
}
