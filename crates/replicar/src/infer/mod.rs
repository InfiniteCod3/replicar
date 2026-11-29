//! The inference: what the replay does not say, chosen where the simulator needs it (docs/v2-plan.md,
//! section 4.2). The simulator asks; an `Inference` answers. `FittedInference` computes its answers, from
//! earlier and later updates.

mod air_schedule;
mod fits;
pub mod recorded;

use std::collections::{HashMap, HashSet};

use rocketsim::{BallState, CarControls, CarState};

pub use air_schedule::{AirSchedule, AirScheduleQuery};
pub use fits::{DodgePlan, GroundSchedule};

use replicar_format::{AirControlSource, FrameIndex};

use crate::air::{self, AirControls};
use crate::decode::{CarLife, GameState, NetworkCar, NetworkReplay, PlayerKey};
use crate::hitbox::Hitbox;
use crate::update_ticks::{UpdateTicks, Withheld, quaternion};
use fits::{FitContext, ScratchArenas};

/// Below this height (UU) a car's updates do not count as airborne for its air controls.
const AIR_MIN_Z: f32 = 50.0;

/// The earliest ground timing shift that counts towards a car's median shift (`control_shift`): a client's
/// late-shown changes fit earlier ones, and in the median they moved the intervals without a fit on the bot
/// match (RESULTS.md, "Client replays: the ground timing fit's shifts").
const MEDIAN_MIN_SHIFT: i64 = -8;

/// A pending dodge press, as the simulator holds it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PressInFlight {
    pub start_tick: u64,
    pub pitch: f32,
    pub yaw: f32,
}

/// What the simulator knows when it asks about a car's update.
pub struct FitQuery<'q> {
    /// The frame of the car's update.
    pub index: usize,
    pub car: &'q NetworkCar,
    /// The car's simulated state (see each question for when).
    pub state: &'q CarState,
    /// The controls the car drives on with at this point.
    pub controls: &'q CarControls,
    /// The update's ticks before its frame.
    pub ticks_before: u64,
    /// The current sim tick and the simulation's ball.
    pub now: u64,
    pub ball: BallState,
    /// The player's hitbox, for the scratch arenas.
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
    /// The pitch, yaw and roll of an airborne car for the interval that starts at frame `index`, given the
    /// network controls it drives on (`controls`), and how they were found (`Lookahead` or `Persisted`). `None`:
    /// no evidence, and the simulator uses the steer.
    fn air_controls(
        &mut self,
        index: usize,
        car: &NetworkCar,
        controls: &CarControls,
    ) -> Option<(AirControls, AirControlSource)>;

    /// The pitch of a flipping car (its flip cancel); `None` leaves the pitch as it is. Asked for every car
    /// update (the inference also learns here that a car stopped flipping).
    fn flip_pitch(&mut self, query: &FitQuery, airborne: bool, pressing: bool) -> Option<f32>;

    /// A dodge press for an airborne car whose dodge counter is about to turn odd.
    fn dodge_start(&mut self, query: &FitQuery) -> Option<DodgePlan>;

    /// The air controls of an airborne car tick by tick to its next update, with the shift of a flip's start
    /// the solution chose (for a flipping car or a pending press).
    fn air_schedule(
        &mut self,
        query: &AirScheduleQuery,
        press: Option<PressInFlight>,
    ) -> Option<(AirSchedule, i32)>;

    /// The ground controls of a car tick by tick to its next update, and a dodge after a fitted ground jump.
    fn ground_schedule(&mut self, query: &FitQuery, dodge_pending: bool) -> Option<GroundChoice>;

    /// The update tick a fit placed this car's update at frame `index` at (ticks before its frame).
    fn ticks_override(&self, life: CarLife, index: usize) -> Option<u64>;

    /// The dodge activated at frame `index` was already planned by a fit.
    fn dodge_handled(&self, life: CarLife, index: usize) -> bool;

    /// The shift, in ticks, by which the car's network controls take effect later than the midpoint rule.
    fn control_shift(&self, life: CarLife) -> Option<i64>;
}

/// What the inference counted.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize)]
pub struct InferenceDiagnostics {
    /// Airborne updates whose interval got an air schedule, and airborne ones refused one.
    pub air_schedules_planned: usize,
    pub air_schedules_refused: usize,
    /// Dodge starts fitted.
    pub dodge_starts_fitted: usize,
}

/// Which inferences `FittedInference` makes.
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct InferenceOptions {
    /// Solve an airborne car's air controls over the span to its next update (offline).
    pub air_lookahead: bool,
    /// Solve an airborne car's air controls tick by tick to its next update's rotation and angular velocity
    /// (offline).
    pub air_schedules: bool,
    /// Fit when the network controls took effect, jump presses, dodge starts and flip cancels (offline).
    pub input_fits: bool,
    /// Fit the timings against the next update instead of the one after it (in sample there).
    pub fit_on_next_update: bool,
    /// Leave the first interval out of the flip-cancel fit when later updates exist (held out).
    pub flip_cancel_holdout: bool,
    /// Infer the tick of the first update after a dodge from the fitted path.
    pub dodge_first_update_tick: bool,
    /// The scratch arenas' random seed.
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
    /// The fitted cancel per car life and update frame (`None`: refused), and the last cancel per car life.
    flip_cancels: HashMap<(CarLife, usize), Option<f32>>,
    last_cancel: HashMap<CarLife, f32>,
    /// The informative ground timing shifts per car life and persisted per player across goals/demos.
    shifts: HashMap<CarLife, Vec<i64>>,
    player_shifts: HashMap<PlayerKey, Vec<i64>>,
    life_player: HashMap<CarLife, PlayerKey>,
    /// Dodges planned by a fit, by car life and activation frame.
    handled: HashSet<(CarLife, usize)>,
    /// Update ticks a fit set, by car life and frame.
    overrides: HashMap<(CarLife, usize), u64>,
    pub diagnostics: InferenceDiagnostics,
}

impl<'a> FittedInference<'a> {
    /// `ticks` places the updates the fits reach for; without it the fits that need update ticks make no
    /// choice.
    #[must_use]
    pub fn new(
        network: &'a NetworkReplay,
        ticks: Option<&'a UpdateTicks>,
        options: InferenceOptions,
        withheld: Withheld<'a>,
    ) -> Self {
        let mut life_player: HashMap<CarLife, PlayerKey> = HashMap::new();
        for frame in &network.frames {
            for car in &frame.cars {
                if let Some(pk) = &car.player {
                    life_player.entry(car.life).or_insert_with(|| pk.clone());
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

    /// Records a fitted dodge: planned, its cancel the car's last, and the first update's tick.
    fn record_dodge(
        &mut self,
        life: CarLife,
        plan: &DodgePlan,
        first_update: Option<(usize, u64)>,
    ) {
        self.handled.insert((life, plan.activation_frame));
        if let Some((frame, ticks)) = first_update {
            self.overrides.insert((life, frame), ticks);
        }
        self.last_cancel.insert(life, plan.cancel);
        self.diagnostics.dodge_starts_fitted += 1;
    }
}

impl Inference for FittedInference<'_> {
    /// The constant control over the span to the next update (with `air_lookahead`), else the persistence of
    /// the control over the last span: per axis the calibrated median share of it, the steer standing in for
    /// yaw (or roll with the handbrake) when the replay has one.
    fn air_controls(
        &mut self,
        index: usize,
        car: &NetworkCar,
        controls: &CarControls,
    ) -> Option<(AirControls, AirControlSource)> {
        let frames = &self.network.frames;
        if self.options.air_lookahead
            && let Some(solved) =
                air::lookahead_controls(frames, index, car, AIR_MIN_Z, self.withheld)
        {
            return Some((solved, AirControlSource::Lookahead));
        }
        let (solved, lag) = air::past_controls(frames, index, car, AIR_MIN_Z)?;
        let keep = |axis: usize, value: f32| value * air::persistence(axis, lag, value.abs());
        let pitch = keep(0, solved.pitch);
        let controls = if car.inputs.steer.is_none() {
            AirControls {
                pitch,
                yaw: keep(1, solved.yaw),
                roll: keep(2, solved.roll),
            }
        } else if controls.handbrake {
            AirControls {
                pitch,
                yaw: keep(1, solved.yaw),
                roll: controls.steer,
            }
        } else {
            AirControls {
                pitch,
                yaw: controls.steer,
                roll: keep(2, solved.roll),
            }
        };
        Some((controls, AirControlSource::Persisted))
    }

    /// A flipping car's cancel is fitted once per update with an angular velocity (cached) and held until the
    /// next; `pressing`: a press from this frame's counters drives the car instead.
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
        if let Some(update_frame) = car
            .body
            .angular_velocity_raw
            .as_ref()
            .map(|v| v.frame.get())
        {
            let key = (life, update_frame);
            if !self.flip_cancels.contains_key(&key) && update_frame == index {
                let mut base = *query.controls;
                if query.controls.handbrake {
                    base.roll = query.controls.steer;
                } else {
                    base.yaw = query.controls.steer;
                }
                let fitted = if query.in_play && !query.new_life {
                    let ctx = self.fit_context();
                    fits::fit_flip_cancel(
                        ctx,
                        query,
                        &base,
                        self.scratch.flip_active(query.hitbox, query.ball),
                    )
                } else {
                    None
                };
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
        let ctx = self.fit_context();
        let car_shift = self.control_shift(query.car.life);
        let plan = fits::fit_dodge_start(
            ctx,
            query,
            self.scratch.flip_active(query.hitbox, query.ball),
            car_shift,
        )?;
        self.record_dodge(query.car.life, &plan, plan.first_update);
        Some(plan)
    }

    fn air_schedule(
        &mut self,
        query: &AirScheduleQuery,
        press: Option<PressInFlight>,
    ) -> Option<(AirSchedule, i32)> {
        if !self.options.air_schedules {
            return None;
        }
        let flip_path = self.options.input_fits && (query.state.is_flipping || press.is_some());
        let ctx = self.fit_context();
        let scratch = if flip_path {
            Some(self.scratch.flip_slot(query.hitbox))
        } else {
            None
        };
        let planned = self.ticks.and_then(|ticks| {
            air_schedule::plan(
                ctx.frames,
                ticks,
                &self.overrides,
                ctx.withheld,
                query,
                press,
                scratch,
            )
        });
        if planned.is_some() {
            self.diagnostics.air_schedules_planned += 1;
        } else if !query.state.is_on_ground() {
            self.diagnostics.air_schedules_refused += 1;
        }
        planned
    }

    fn ground_schedule(&mut self, query: &FitQuery, dodge_pending: bool) -> Option<GroundChoice> {
        if !self.options.input_fits {
            return None;
        }
        let ctx = self.fit_context();
        let life = query.car.life;
        let car_shift = self.control_shift(life);
        // A jump and a dodge inside two updates are fitted together when they can be; try before
        // ground timing so relaxing ground timing's second-update check never steals a ground flip.
        let flip = if dodge_pending {
            None
        } else {
            let (scratch, ball_parked) = self.scratch.ground_slot(query.hitbox);
            fits::fit_ground_flip(ctx, query, scratch, ball_parked, car_shift)
        };
        if let Some(flip) = flip {
            if let Some(plan) = &flip.dodge {
                self.record_dodge(life, plan, None);
            }
            if let Some((frame, ticks)) = flip.first_update {
                self.overrides.insert((life, frame), ticks);
            }
            return Some(GroundChoice {
                schedule: flip.schedule,
                dodge: flip.dodge,
            });
        }
        // For a leading car whose jump counter already turned odd->even before takeoff,
        // `fit_ground_timing` sees unchanged counters and would steal the takeoff interval
        // (polluting `shifts` and blocking `fit_jump_timing`/`plan_early_presses`).
        let lead_takeoff = car_shift.is_some_and(|s| s >= 6)
            && query.state.is_on_ground()
            && !query.state.has_jumped
            && !query.state.is_jumping
            && {
                let up = query.state.phys.rot_mat.z_axis;
                let frames = ctx.frames;
                let t0 = ctx.timeline(query.index);
                let mut taking_off = false;
                for g in query.index + 1..frames.len() {
                    if ctx.timeline(g) - t0 > 48 || !ctx.in_play(g) || ctx.withheld(g) {
                        break;
                    }
                    let Some(other) = frames[g]
                        .cars
                        .iter()
                        .find(|c| c.life == life && c.player == query.car.player)
                    else {
                        break;
                    };
                    if let Some(v) = other
                        .body
                        .linear_velocity
                        .as_ref()
                        .filter(|v| v.frame.get() == g)
                    {
                        taking_off = glam::Vec3A::from(v.value).dot(up) > 150.0;
                        break;
                    }
                }
                taking_off
            };
        let timing = if lead_takeoff {
            None
        } else {
            let (scratch, ball_parked) = self.scratch.ground_slot(query.hitbox);
            fits::fit_ground_timing(ctx, query, scratch, ball_parked, car_shift)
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
        let (scratch, ball_parked) = self.scratch.ground_slot(query.hitbox);
        if let Some(mut schedule) =
            fits::fit_jump_timing(ctx, query, scratch, ball_parked, !dodge_pending, car_shift)
        {
            // The other controls of a car with a fitted control shift follow the shift and the ramps, as in an
            // interval without a fit: a jump fitted with the other controls on the midpoint rule leaves them to it.
            schedule.jump_only &= self.control_shift(life).is_some();
            return Some(GroundChoice {
                schedule,
                dodge: None,
            });
        }
        None
    }

    fn ticks_override(&self, life: CarLife, index: usize) -> Option<u64> {
        self.overrides.get(&(life, index)).copied()
    }

    fn dodge_handled(&self, life: CarLife, index: usize) -> bool {
        self.handled.contains(&(life, index))
    }

    /// The median of the car's last 15 informative shifts, once it has 5 (falling back to the player's
    /// persisted shift across goals/demolitions); 0 is no shift.
    fn control_shift(&self, life: CarLife) -> Option<i64> {
        let history = self
            .shifts
            .get(&life)
            .filter(|v| v.len() >= 5)
            .or_else(|| {
                self.life_player
                    .get(&life)
                    .and_then(|pk| self.player_shifts.get(pk))
                    .filter(|v| v.len() >= 5)
            })?;
        let mut recent: Vec<i64> = history[history.len().saturating_sub(15)..].to_vec();
        recent.sort_unstable();
        let median = recent[recent.len() / 2];
        (median != 0).then_some(median)
    }
}

/// Pre-seeds `player_shifts` for clearly leading (remote) players from flat-floor jump takeoff delays across the
/// replay, so their first life starts shifted instead of running unshifted during warmup (`>= 5` ground-timing
/// samples). Every clean floor takeoff matches against jump presses in both directions (`[-36, +8]` ticks) so
/// local players (`shift <= 0`) are never survivorship-biased into false positives; lag-free replays and local
/// players (`median < 6` or `q25 < 4`) are left unseeded.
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
    let first_time = f64::from(frames[0].time);
    let tick_of = |f: usize| ((f64::from(frames[f].time) - first_time) * 120.0).round() as i64;

    let mut prev_jump_raw: HashMap<CarLife, u8> = HashMap::new();
    let mut last_ground: HashMap<CarLife, (i64, f32)> = HashMap::new();
    // Per `(life, active_run)`: jump press change-ticks and clean flat-floor takeoff ticks.
    let mut presses: HashMap<(CarLife, u32), Vec<i64>> = HashMap::new();
    let mut takeoffs: HashMap<(CarLife, u32), Vec<i64>> = HashMap::new();
    let mut run_id: u32 = 0;
    let mut in_run = false;

    for f in 0..frames.len() {
        let frame = &frames[f];
        let active = !withheld.contains(f)
            && frame
                .game_state
                .as_ref()
                .is_some_and(|g| g.value == GameState::Active);
        if !active {
            if in_run {
                run_id = run_id.wrapping_add(1);
                in_run = false;
            }
            last_ground.clear();
            prev_jump_raw.clear();
            continue;
        }
        in_run = true;
        let tf = tick_of(f);
        let spacing = if f == 0 {
            4
        } else {
            (tf - tick_of(f - 1)).max(0)
        };
        let change_tick = tf - 2 - spacing / 2;
        let fi = FrameIndex(f as u32);

        for car in &frame.cars {
            if !life_player.contains_key(&car.life) {
                continue;
            }
            if let Some(raw) = car
                .inputs
                .jump_active_raw
                .as_ref()
                .filter(|r| r.frame == fi)
            {
                let prev = prev_jump_raw.insert(car.life, raw.value);
                if raw.value % 2 == 1 && prev.is_some_and(|p| p % 2 == 0) {
                    presses
                        .entry((car.life, run_id))
                        .or_default()
                        .push(change_tick);
                }
            }
            if let (Some(pos), Some(vel), Some(rot)) = (
                car.body.position.as_ref().filter(|p| p.frame == fi),
                car.body.linear_velocity.as_ref().filter(|v| v.frame == fi),
                car.body.rotation.as_ref().filter(|r| r.frame == fi),
            ) {
                let Some(q) = quaternion(rot.value) else {
                    continue;
                };
                let up_z = (q * glam::Vec3A::Z).z;
                let before = ticks
                    .cars
                    .get(&(car.life, fi))
                    .copied()
                    .or(ticks.car_median[f])
                    .map_or(spacing / 2, i64::from)
                    .min(spacing);
                let server_tick = tf - before;
                let vz = vel.value[2];
                if pos.value[2] < 40.0 && vz.abs() < 60.0 && up_z > 0.9 {
                    last_ground.insert(car.life, (server_tick, vz));
                } else if let Some((t_prev, prev_vz)) = last_ground.remove(&car.life) {
                    let dt = server_tick - t_prev;
                    let dvz = vz - prev_vz;
                    if dt > 0 && dt <= 14 && dvz >= 240.0 && vz <= 550.0 {
                        let ticks_after =
                            ((dvz - 291.7) / 6.74).clamp(0.0, (dt - 1) as f32).round() as i64;
                        let t_takeoff = (server_tick - ticks_after).clamp(t_prev + 1, server_tick);
                        takeoffs
                            .entry((car.life, run_id))
                            .or_default()
                            .push(t_takeoff);
                    }
                }
            }
        }
    }

    for life_presses in presses.values_mut() {
        life_presses.sort_unstable();
    }
    let mut samples: HashMap<PlayerKey, Vec<i64>> = HashMap::new();
    for ((life, rid), life_takeoffs) in takeoffs {
        let Some(pk) = life_player.get(&life) else {
            continue;
        };
        let Some(life_presses) = presses.get(&(life, rid)) else {
            continue;
        };
        for t_takeoff in life_takeoffs {
            let lo = t_takeoff - 36;
            let hi = t_takeoff + 8;
            let start = life_presses.partition_point(|&pt| pt < lo);
            let end = life_presses.partition_point(|&pt| pt <= hi);
            // Match unambiguous single jump press in `[t_takeoff - 36, t_takeoff + 8]`.
            if end == start + 1 {
                let shift = t_takeoff - life_presses[start];
                samples.entry(pk.clone()).or_default().push(shift);
            }
        }
    }

    let mut seeded = HashMap::new();
    for (pk, mut vals) in samples {
        if vals.len() < MIN_SAMPLES {
            continue;
        }
        vals.sort_unstable();
        let med = vals[vals.len() / 2];
        let q25 = vals[vals.len() / 4];
        if med >= LEAD_MIN_SHIFT && q25 >= MIN_Q25_SHIFT {
            seeded.insert(pk, vec![med; 5]);
        }
    }
    seeded
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode::{ActorId, NetworkBody, NetworkInputs};
    use crate::testkit::{frame, replay, sent};

    fn make_car(
        life: CarLife,
        pk: &PlayerKey,
        f: u32,
        pos_z: f32,
        vz: f32,
        jump_raw: Option<u8>,
    ) -> NetworkCar {
        NetworkCar {
            life,
            player: Some(pk.clone()),
            player_link_active: true,
            team: None,
            body_product_id: None,
            body: NetworkBody {
                position: Some(sent([0.0, 0.0, pos_z], f)),
                rotation: Some(sent([0.0, 0.0, 0.0, 1.0], f)),
                linear_velocity: Some(sent([0.0, 0.0, vz], f)),
                ..NetworkBody::default()
            },
            boost: None,
            boost_raw: None,
            inputs: NetworkInputs {
                jump_active_raw: jump_raw.map(|v| sent(v, f)),
                ..NetworkInputs::default()
            },
            spawn_pose: None,
        }
    }

    #[test]
    fn seed_leading_player_shifts_detects_remote_and_skips_local_and_lag_free() {
        let remote_life = CarLife {
            actor: ActorId(1),
            created: FrameIndex(0),
        };
        let local_life = CarLife {
            actor: ActorId(2),
            created: FrameIndex(0),
        };
        let remote_pk = PlayerKey("remote".to_owned());
        let local_pk = PlayerKey("local".to_owned());
        let mut life_player = HashMap::new();
        life_player.insert(remote_life, remote_pk.clone());
        life_player.insert(local_life, local_pk.clone());

        // 30 Hz frames (spacing = 4 ticks -> change_tick(f) = 4*f - 4).
        // 5 floor takeoffs spaced 40 frames (160 ticks) apart.
        // Remote press arrives 4 frames (16 ticks) before takeoff; local press arrives at takeoff.
        let mut frames = Vec::new();
        let mut remote_raw = 0u8;
        let mut local_raw = 0u8;
        for f in 0u32..220 {
            let mut nf = frame(f, (4 * f) as f32 / 120.0, 4.0 / 120.0);
            let phase = f % 40;
            let (r_jump, r_z, r_vz) = if phase == 10 {
                remote_raw = remote_raw.wrapping_add(1);
                (Some(remote_raw), 17.0, 0.0)
            } else if phase == 14 {
                // Takeoff right at frame 14 (server_tick = 4*14 - 2 = 54, change_tick(10) = 36 -> shift = +16..+18).
                (None, 30.0, 305.0)
            } else if phase == 16 {
                remote_raw = remote_raw.wrapping_add(1);
                (Some(remote_raw), 60.0, 200.0)
            } else {
                (None, 17.0, 0.0)
            };
            let (l_jump, l_z, l_vz) = if phase == 14 {
                local_raw = local_raw.wrapping_add(1);
                (Some(local_raw), 30.0, 305.0)
            } else if phase == 16 {
                local_raw = local_raw.wrapping_add(1);
                (Some(local_raw), 60.0, 200.0)
            } else {
                (None, 17.0, 0.0)
            };
            // Frame 0 establishes initial even counter so rising edge is unambiguous.
            let r_j = if f == 0 { Some(0) } else { r_jump };
            let l_j = if f == 0 { Some(0) } else { l_jump };
            nf.cars
                .push(make_car(remote_life, &remote_pk, f, r_z, r_vz, r_j));
            nf.cars
                .push(make_car(local_life, &local_pk, f, l_z, l_vz, l_j));
            frames.push(nf);
        }
        let net = replay(frames);
        let mut ticks = UpdateTicks {
            ball: vec![None; net.frames.len()],
            ball_run_of: vec![None; net.frames.len()],
            car_median: vec![Some(2); net.frames.len()],
            ..UpdateTicks::default()
        };
        let seeded =
            seed_leading_player_shifts(&net, Some(&ticks), Withheld::default(), &life_player);
        assert!(
            seeded
                .get(&remote_pk)
                .is_some_and(|v| v.len() == 5 && (14..=18).contains(&v[0])),
            "expected remote player seeded around +16, got {seeded:?}"
        );
        assert!(
            !seeded.contains_key(&local_pk),
            "local player must never be seeded: {seeded:?}"
        );

        // Lag-free replays must never be seeded.
        ticks.lag_free = true;
        let seeded_lf =
            seed_leading_player_shifts(&net, Some(&ticks), Withheld::default(), &life_player);
        assert!(seeded_lf.is_empty());

        // Withheld frames must be ignored cleanly.
        ticks.lag_free = false;
        let all_withheld = vec![true; net.frames.len()];
        let seeded_wh = seed_leading_player_shifts(
            &net,
            Some(&ticks),
            Withheld(Some(&all_withheld)),
            &life_player,
        );
        assert!(seeded_wh.is_empty());
    }
}
