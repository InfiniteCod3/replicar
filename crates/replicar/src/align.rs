//! Contact alignment (docs/glossary.md): the car updates before each ball contact moved by a tick or two so
//! that a simulated hit reproduces the ball's next update. Offline: it uses the ball's update after the hit.
//!
//! The car and the ball are placed on the timeline by separately inferred update ticks, so their relative
//! timing is known only to a tick or two, and a tick is 8-25 UU of closing distance at the speeds of a hit:
//! the simulated car may graze or miss the ball, or hit it with the wrong impulse. A first simulation without
//! the expensive fits finds the ball contacts (`annotate`) and the cars' states. For each contact the car's
//! update before the hit is placed -3..=+3 ticks off in a scratch arena, the hit is simulated to the ball's
//! next update, and the shift whose ball velocity is closest to that update is kept when it beats the
//! unshifted one clearly. A car's run of chained updates moves as a whole, by the median of its contacts'
//! shifts when they agree.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use glam::{Mat3A, Vec3A};
use replicar_format::FrameIndex;
use rocketsim::{
    Arena, ArenaConfig, ArenaMemWeightMode, BallState, BoostPadConfig, CarControls, CarState,
    GameMode,
};

use crate::annotate::{Annotator, ball_intervals};
use crate::decode::{CarLife, NetworkBody, NetworkInputs, NetworkReplay, PlayerKey};
use crate::hitbox::Hitbox;
use crate::infer::{FittedInference, InferenceOptions};
use crate::simulate::{SimulationOptions, simulate};
use crate::update_ticks::{UpdateTicks, Withheld, quaternion};
use crate::{Error, Meshes};

/// Shifts tried, in ticks the car update is later (+) or earlier (-) than its update tick says.
const SHIFTS: std::ops::RangeInclusive<i64> = -3..=3;
/// A shift is kept only when it lowers the ball residual (`vel + POS_WEIGHT * pos + ANG_WEIGHT * ang`)
/// by at least this.
const MIN_IMPROVEMENT: f32 = 30.0;
/// The best shift must reproduce the ball's velocity this closely (UU/s) to be believed.
const MAX_RESIDUAL: f32 = 100.0;
/// Weight (UU/s per UU) on post-hit ball position residual so straight-on hits break velocity ties.
const POS_WEIGHT: f32 = 8.0;
/// Weight (UU/s per rad/s) on post-hit ball angular velocity residual when `angular_velocity_raw` is
/// fresh on the post-hit update, breaking `±1` tick timing ties on grazing and flip touches.
const ANG_WEIGHT: f32 = 6.0;
/// The car update the simulation starts from is at most this many ticks before the hit.
const MAX_LEAD_TICKS: i64 = 14;
/// How far back in ticks before `frame_a` to look for the hitting car's last update.
const LOOKBACK_TICKS: i64 = 24;
/// Shifts within this combined residual of the best are equivalent; the smallest one wins.
const TIE: f32 = 10.0;
/// Strong-proof thresholds for soft ±1 resolution when a run is pinned at `lo == hi` by rounding/jitter.
const SOFT_MAX_VEL: f32 = 60.0;
const SOFT_MIN_GAIN: f32 = 80.0;
/// Never shift a run so an entry lands more than this many ticks past its frame's real time.
const MIN_SOFT_REAL_LAG: f64 = -0.85;
/// Other non-demoed cars within this distance (UU) of the ball at `fa` or `fb` are included in a
/// multi-car scratch arena so kickoffs and 50/50 challenges reproduce the combined ball impulse.
const NEAR_CAR_RADIUS: f32 = 550.0;

/// What the alignment did.
#[derive(Debug, Default, Clone, PartialEq, Eq, serde::Serialize)]
pub struct AlignmentSummary {
    /// Ball contacts attributed to a player, and those whose hit could be simulated.
    pub contacts: usize,
    pub fitted: usize,
    /// Fitted contacts whose best shift was not zero, by shift.
    pub shifted: usize,
    pub shifts: BTreeMap<i64, usize>,
    /// Car runs moved as a whole.
    pub moved_runs: usize,
}

/// A body's exact physics at an update.
#[derive(Debug, Clone, Copy)]
struct Update {
    pos: Vec3A,
    vel: Vec3A,
    rot: Mat3A,
    /// rad/s.
    ang: Vec3A,
    /// Whether `angular_velocity_raw` was observed fresh at this update's frame.
    has_ang: bool,
}

impl Update {
    /// The update of `body` at `frame`, with position, velocity and rotation; a missing angular velocity is
    /// zero (with `has_ang = false`).
    fn at(body: &NetworkBody, frame: usize) -> Option<Self> {
        let at = |f: FrameIndex| f.get() == frame;
        let pos = body.position.as_ref().filter(|v| at(v.frame))?.value;
        let vel = body.linear_velocity.as_ref().filter(|v| at(v.frame))?.value;
        let rot = body.rotation.as_ref().filter(|v| at(v.frame))?.value;
        let ang_raw = body
            .angular_velocity_raw
            .as_ref()
            .filter(|v| at(v.frame))
            .map(|v| v.value);
        Some(Self {
            pos: Vec3A::from(pos),
            vel: Vec3A::from(vel),
            rot: Mat3A::from_quat(quaternion(rot)?),
            ang: Vec3A::from(ang_raw.unwrap_or([0.0; 3])) * 0.01,
            has_ang: ang_raw.is_some(),
        })
    }

    fn ball(self) -> BallState {
        let mut ball = BallState::default();
        ball.phys.pos = self.pos;
        ball.phys.vel = self.vel;
        ball.phys.rot_mat = self.rot;
        ball.phys.ang_vel = self.ang;
        ball
    }

    fn apply_to_car(self, mut car: CarState) -> CarState {
        car.phys.pos = self.pos;
        car.phys.vel = self.vel;
        car.phys.rot_mat = self.rot;
        car.phys.ang_vel = self.ang;
        car
    }
}

fn fallback_controls(inputs: &NetworkInputs) -> CarControls {
    CarControls {
        throttle: inputs.throttle.as_ref().map_or(0.0, |v| v.value),
        steer: inputs.steer.as_ref().map_or(0.0, |v| v.value),
        handbrake: inputs.handbrake.as_ref().is_some_and(|v| v.value),
        boost: inputs
            .boost_active_raw
            .as_ref()
            .is_some_and(|v| v.value % 2 == 1),
        ..CarControls::default()
    }
}

fn consensus_median(shifts: &mut [i64]) -> Option<i64> {
    shifts.sort_unstable();
    let median = shifts[shifts.len() / 2];
    let agree = shifts.iter().filter(|&&s| (s - median).abs() <= 1).count();
    (median != 0 && agree * 4 >= shifts.len() * 3).then_some(median)
}

/// One ball contact of the first simulation that the annotation gave to a player.
struct Contact {
    frame_a: usize,
    frame_b: usize,
    hit_tick: i64,
    tick_a: i64,
    tick_b: i64,
    player: usize,
}

/// Boundary statistics for placing a chained run at candidate `start`.
#[derive(Debug, Clone, Copy)]
struct BoundaryStats {
    oob: usize,
    max_over: i64,
    min_rlag: f64,
    viol: f64,
}

fn clamp_before(tick_f: i64, prev_tick: Option<i64>, server_tick: i64) -> u32 {
    let gap = prev_tick.map_or(i64::MAX, |prev| (tick_f - prev).max(0));
    (tick_f - server_tick).clamp(0, gap) as u32
}

/// Combined post-hit ball residual `(cost, vel_err)` where `cost >= vel_err >= 0`.
/// Spin error is included only when `target.has_ang` is true; `vel_err` remains pure linear
/// velocity error so `MAX_RESIDUAL` gates strictly on `vel_err`.
fn ball_contact_residual(end_ball: &BallState, target: Update) -> Option<(f32, f32)> {
    let vel_err = (end_ball.phys.vel - target.vel).length();
    let pos_err = (end_ball.phys.pos - target.pos).length();
    let ang_err = if target.has_ang {
        (end_ball.phys.ang_vel - target.ang).length()
    } else {
        0.0
    };
    let cost = vel_err + POS_WEIGHT * pos_err + ANG_WEIGHT * ang_err;
    (vel_err.is_finite() && cost.is_finite()).then_some((cost, vel_err))
}

/// True when the unshifted cost is within `TIE` of zero. Since all candidate costs are
/// non-negative, no other shift can beat `0` or reach `SOFT_MIN_GAIN`.
fn can_early_exit_unshifted(unshifted_cost: f32) -> bool {
    unshifted_cost.is_finite() && unshifted_cost <= TIE
}

/// Selects `(chosen, best_vel, gain)` for the primary car from `(s0, cost, vel_err, total_abs_shift)`
/// residuals, comparing `best_cost` against the best `s0 == 0` cost so another car's shift `s1` is
/// never attributed to `s0`.
fn select_contact_shift(residuals: &[(i64, f32, f32, i64)]) -> Option<(i64, f32, f32)> {
    if !residuals.iter().any(|r| r.3 == 0) {
        return None;
    }
    let s0_zero_cost = residuals
        .iter()
        .filter(|r| r.0 == 0)
        .map(|r| r.1)
        .min_by(f32::total_cmp)?;
    let &(_, best_cost, best_vel, _) = residuals.iter().min_by(|a, b| a.1.total_cmp(&b.1))?;
    // Only a shift that reproduces the ball's velocity is believed.
    if best_vel > MAX_RESIDUAL {
        return None;
    }
    let chosen = if s0_zero_cost <= best_cost + TIE {
        0
    } else if s0_zero_cost - best_cost >= MIN_IMPROVEMENT {
        residuals
            .iter()
            .filter(|r| r.1 <= best_cost + TIE)
            .min_by(|a, b| {
                a.3.cmp(&b.3)
                    .then(a.0.abs().cmp(&b.0.abs()))
                    .then(a.1.total_cmp(&b.1))
            })
            .map_or(0, |r| r.0)
    } else {
        // Ambiguous: slightly favors a non-zero shift without meeting MIN_IMPROVEMENT; abstain rather
        // than diluting strong votes with a synthetic 0.
        return None;
    };
    let gain = if chosen == 0 {
        0.0
    } else {
        s0_zero_cost - best_cost
    };
    Some((chosen, best_vel, gain))
}

/// Selects `(chosen_s1, best_vel, gain)` for the secondary car `p1` from joint
/// `(s0, s1, cost, vel_err)` evaluations, reusing `select_contact_shift` so `s0`'s shift is never
/// attributed to `s1`. Non-zero shifts require `min_{s0} cost(s0, 0) - best_cost >= MIN_IMPROVEMENT`
/// (proving `p1` changed the ball outcome); a `0` vote is emitted only when `p1` strictly constrains
/// the hit against neighboring `s1 = ±1` shifts so nearby non-touching cars never dilute `p1`'s
/// real contact votes.
fn select_secondary_contact_shift(joint: &[(i64, i64, f32, f32)]) -> Option<(i64, f32, f32)> {
    let projected: Vec<(i64, f32, f32, i64)> = joint
        .iter()
        .map(|&(s0, s1, cost, vel_err)| (s1, cost, vel_err, s0.abs() + s1.abs()))
        .collect();
    let (chosen, best_vel, gain) = select_contact_shift(&projected)?;
    if chosen != 0 {
        return Some((chosen, best_vel, gain));
    }
    let neighbor_best = |s1_target: i64| -> Option<f32> {
        joint
            .iter()
            .filter(|r| r.1 == s1_target)
            .map(|r| r.2)
            .min_by(f32::total_cmp)
    };
    let s1_zero_cost = neighbor_best(0)?;
    let constrained = match (neighbor_best(-1), neighbor_best(1)) {
        (Some(l), Some(r)) => l > s1_zero_cost + TIE && r > s1_zero_cost + TIE,
        _ => false,
    };
    constrained.then_some((0, best_vel, 0.0))
}

/// Light arena config with boost pads disabled (`align_contacts` never seeds pad cooldowns or scores
/// boost, so disabling pads avoids 34 pad checks per tick and prevents cross-contact pad cooldown
/// leakage across cached arenas).
fn make_light_arena_config(mode: GameMode) -> ArenaConfig {
    let mut cfg = ArenaConfig::new(mode);
    cfg.mem_weight_mode = ArenaMemWeightMode::Balanced;
    cfg.mutators.boost_pads_enabled = false;
    if !matches!(mode, GameMode::TheVoid) {
        cfg.custom_boost_pads = Some(vec![BoostPadConfig {
            pos: Vec3A::new(0.0, 0.0, -10_000.0),
            is_big: false,
        }]);
    }
    cfg
}

/// Creates a scratch arena warmed up by `EXTRA_HIT_WARMUP_TICKS` before adding cars so rebasing
/// active `last_extra_hit_tick` ages (`<= 24` ticks) never underflows tick 0 on the first shift.
/// Each entry pairs a car's hitbox with whether it shares the primary car's team (`true` => Blue,
/// `false` => Orange) so `DemoMode::Normal` preserves teammate demo immunity.
fn make_warmed_arena(mode: GameMode, cars: &[(Hitbox, bool)]) -> Arena {
    let mut arena = Arena::new_with_config(make_light_arena_config(mode));
    for _ in 0..crate::restore::EXTRA_HIT_WARMUP_TICKS {
        arena.step_tick();
    }
    for &(hitbox, same_team) in cars {
        let team = if same_team {
            rocketsim::Team::Blue
        } else {
            rocketsim::Team::Orange
        };
        arena.add_car(team, hitbox.config());
    }
    arena
}

fn cached_multi_arena<'a>(
    cache: &'a mut HashMap<Vec<(Hitbox, bool)>, Arena>,
    key: &[(Hitbox, bool)],
    mode: GameMode,
) -> &'a mut Arena {
    cache
        .entry(key.to_vec())
        .or_insert_with(|| make_warmed_arena(mode, key))
}

fn rebased_extra_hit_tick(
    exported_hit: Option<u64>,
    source_tick: u64,
    arena_tick: u64,
) -> Option<u64> {
    exported_hit.and_then(|lt| arena_tick.checked_sub(source_tick.checked_sub(lt)?))
}

/// Remaps `cs.bump_cooldown_victim` from global player index to the local index in `local_players`
/// (`[player, others[0].player, ...]`). When the victim is absent from the scratch arena, clears both
/// victim and timer so `timer > 0` with `None` does not block bumps against every car.
fn remap_bump_cooldown(cs: &mut CarState, local_players: &[usize]) {
    let Some(global_victim) = cs.bump_cooldown_victim else {
        return;
    };
    if let Some(local_victim) = local_players.iter().position(|&p| p == global_victim) {
        cs.bump_cooldown_victim = Some(local_victim);
    } else {
        cs.bump_cooldown_victim = None;
        cs.bump_cooldown_timer = 0.0;
    }
}

fn ensure_ball_prefix(
    ball_arena: &mut Arena,
    ball_prefix: &mut Vec<BallState>,
    ball_a: Update,
    tick_a: i64,
    target_tick: i64,
) {
    if target_tick < tick_a {
        return;
    }
    let need = (target_tick - tick_a) as usize + 1;
    if ball_prefix.is_empty() {
        ball_arena.clear_persistent_manifolds();
        ball_arena.set_ball_state(ball_a.ball());
        ball_prefix.push(*ball_arena.get_ball_state());
    }
    while ball_prefix.len() < need {
        ball_arena.step_tick();
        ball_prefix.push(*ball_arena.get_ball_state());
    }
}

fn run_boundary_stats(
    entries: &[(FrameIndex, i64)],
    start: i64,
    real_tick: impl Fn(usize) -> f64,
    window: impl Fn(usize) -> f64,
) -> BoundaryStats {
    let mut oob = 0usize;
    let mut max_over = 0i64;
    let mut min_rlag = f64::INFINITY;
    let mut viol = 0.0f64;
    for &(frame, k) in entries {
        let f = frame.get();
        let tf = real_tick(f).round() as i64;
        let gap = if f == 0 {
            window(0).round() as i64
        } else {
            (tf - real_tick(f - 1).round() as i64).max(0)
        };
        let lag = tf - (start + k);
        if lag < 0 {
            oob += 1;
            max_over = max_over.max(-lag);
        } else if lag > gap {
            oob += 1;
            max_over = max_over.max(lag - gap);
        }
        let rlag = real_tick(f) - (start + k) as f64;
        min_rlag = min_rlag.min(rlag);
        viol += (-rlag).max(0.0) + (rlag - window(f)).max(0.0);
    }
    BoundaryStats {
        oob,
        max_over,
        min_rlag,
        viol,
    }
}

/// `ticks` with the car updates before ball contacts moved by their fitted shifts. A lag-free
/// (server-saved) replay or one with every car update at its frame's tick is returned unchanged.
/// RocketSim's meshes must be loaded.
pub fn align_contacts(
    network: &NetworkReplay,
    ticks: &UpdateTicks,
    meshes: &Meshes,
    inference: InferenceOptions,
    options: &SimulationOptions,
) -> Result<(UpdateTicks, AlignmentSummary), Error> {
    let mut aligned = ticks.clone();
    let mut summary = AlignmentSummary::default();
    if ticks.lag_free || ticks.cars.values().all(|&t| t == 0) {
        return Ok((aligned, summary));
    }
    // The first simulation: only its contacts, the players that made them and rough car states are needed,
    // so the expensive fits (the air schedules and the input fits) are left out.
    let withheld = Withheld(options.withheld.as_deref());
    let mut first = FittedInference::new(
        network,
        Some(ticks),
        InferenceOptions {
            air_schedules: false,
            input_fits: false,
            ..inference
        },
        withheld,
    );
    let mut annotator = Annotator::new(ball_intervals(&network.frames, ticks, withheld));
    let mut contacts = Vec::new();
    // Each frame's sim tick and car states, plus per-player per-replay-tick controls and states at update ticks.
    const CTL_BASE: i64 = 64;
    let frames = &network.frames;
    let first_time = f64::from(frames.first().map_or(0.0, |f| f.time));
    let last_t = f64::from(frames.last().map_or(0.0, |f| f.time));
    let ctl_slots =
        (((last_t - first_time) * 120.0).round() as i64 + CTL_BASE + 256).max(256) as usize;
    let mut states: Vec<(u64, Vec<CarState>)> = Vec::with_capacity(network.frames.len());
    let mut tick_controls: Vec<Vec<Option<CarControls>>> = Vec::new();
    let mut tick_controls_oob: Vec<HashMap<i64, CarControls>> = Vec::new();
    let mut updated_tick_states: Vec<Vec<(i64, u64, CarState)>> = Vec::new();
    let simulation = simulate(
        network,
        Some(ticks),
        &mut first,
        meshes,
        options.clone(),
        |frame| {
            for contact in annotator.annotate(&frame).ball_contacts {
                if let Some(player) = contact.player {
                    contacts.push(Contact {
                        frame_a: contact.frame_a,
                        frame_b: frame.index.get(),
                        hit_tick: contact.replay_tick as i64,
                        tick_a: contact.tick_from as i64,
                        tick_b: contact.tick_to as i64,
                        player: usize::from(player.0),
                    });
                }
            }
            let offset = frame.replay_tick as i64 - frame.state.tick_count as i64;
            for record in &frame.ticks {
                let rep_tick = record.sim_tick as i64 + offset;
                if tick_controls.len() < record.cars.len() {
                    tick_controls.resize_with(record.cars.len(), || vec![None; ctl_slots]);
                    tick_controls_oob.resize_with(record.cars.len(), HashMap::new);
                }
                let slot = usize::try_from(rep_tick + CTL_BASE)
                    .ok()
                    .filter(|&i| i < ctl_slots);
                for (p, car) in record.cars.iter().enumerate() {
                    if let Some(i) = slot {
                        tick_controls[p][i] = Some(car.controls);
                    } else {
                        tick_controls_oob[p].insert(rep_tick, car.controls);
                    }
                }
            }
            if !frame.updated_players.is_empty() {
                if updated_tick_states.len() < frame.state.cars.len() {
                    updated_tick_states.resize_with(frame.state.cars.len(), Vec::new);
                }
                for &player in &frame.updated_players {
                    let p = player.get();
                    for record in &frame.ticks {
                        if let Some(car) = record.cars.get(p) {
                            let rep_tick = record.sim_tick as i64 + offset;
                            updated_tick_states[p].push((rep_tick, record.sim_tick, *car));
                        }
                    }
                    if let Some((_, car)) = frame.state.cars.get(p) {
                        updated_tick_states[p].push((
                            frame.replay_tick as i64,
                            frame.state.tick_count,
                            *car,
                        ));
                    }
                }
            }
            states.push((
                frame.state.tick_count,
                frame.state.cars.iter().map(|(_, car)| *car).collect(),
            ));
        },
    )?;
    for v in &mut updated_tick_states {
        v.sort_by_key(|e| e.0);
    }

    let real_tick = |f: usize| (f64::from(frames[f].time) - first_time) * 120.0;
    let timeline = |f: usize| real_tick(f).round() as i64;
    let window = |f: usize| {
        if f == 0 {
            f64::from(frames[0].delta * 120.0).max(1.0)
        } else {
            real_tick(f) - real_tick(f - 1)
        }
    };
    let before_at = |f: usize, server_tick: i64| {
        clamp_before(timeline(f), f.checked_sub(1).map(timeline), server_tick)
    };
    let current_life = |fb: usize, key: &PlayerKey| {
        frames[fb]
            .current_cars()
            .into_iter()
            .find(|c| c.player.as_ref() == Some(key))
            .map(|c| c.life)
    };
    // Walk back in ticks (not frames, so 120 Hz replays work too) for a car's last pre-hit update.
    let find_car_update =
        |life: CarLife, fa: usize, fb: usize, hit_tick: i64, tick_b_cap: Option<i64>| {
            let mut g = fb;
            loop {
                if let Some(car) = frames[g].cars.iter().find(|c| c.life == life)
                    && let Some(upd) = Update::at(&car.body, g)
                {
                    let gap = (timeline(g) - timeline(g.saturating_sub(1))).max(0) as u32;
                    let before = ticks
                        .cars
                        .get(&(life, FrameIndex(g as u32)))
                        .copied()
                        .or(ticks.car_median.get(g).copied().flatten())
                        .unwrap_or(gap / 2);
                    let tick = timeline(g) - i64::from(before);
                    if tick <= hit_tick + 1 && tick_b_cap.is_none_or(|tb| tick < tb) {
                        return (hit_tick - tick <= MAX_LEAD_TICKS).then_some((g, tick, car, upd));
                    }
                }
                if g == 0 || timeline(fa) - timeline(g) > LOOKBACK_TICKS {
                    return None;
                }
                g -= 1;
            }
        };
    let lookup_exported = |p: usize, tick: i64, g: usize| -> Option<(u64, CarState)> {
        let (st, exp) = updated_tick_states
            .get(p)
            .and_then(|v| {
                let pos = v.partition_point(|e| e.0 <= tick);
                let i = pos.checked_sub(1)?;
                (v[i].0 == tick).then_some((v[i].1, v[i].2))
            })
            .or_else(|| {
                let (st, cars) = states.get(g)?;
                Some((*st, *cars.get(p)?))
            })
            .unwrap_or_else(|| (0, CarState::default()));
        if (st == 0 && exp.phys.pos == Vec3A::ZERO) || exp.is_demoed {
            return None;
        }
        Some((st, exp))
    };
    let mut ball_arena = Arena::new_with_config(make_light_arena_config(GameMode::Soccar));
    // Replay-scoped warmed scratch arenas keyed by hitbox and relative-team signature.
    let mut single_arenas: HashMap<Hitbox, Arena> = HashMap::new();
    let mut multi_arenas: HashMap<Vec<(Hitbox, bool)>, Arena> = HashMap::new();

    struct ContactVote {
        car_run: Option<usize>,
        ball_run: Option<usize>,
        vote_ball: bool,
        life: CarLife,
        frame_g: usize,
        car_tick: i64,
        shift: i64,
        best_vel: f32,
        gain: f32,
    }
    struct OtherCar {
        player: usize,
        life: CarLife,
        frame_g: usize,
        hitbox: Hitbox,
        same_team: bool,
        car_tick: i64,
        source_tick: u64,
        exported_last_extra_hit_tick: Option<u64>,
        car_state: CarState,
        fallback_controls: CarControls,
    }
    let mut contact_votes: Vec<ContactVote> = Vec::new();
    let mut others: Vec<OtherCar> = Vec::new();
    let mut multi_key: Vec<(Hitbox, bool)> = Vec::new();
    let mut local_players: Vec<usize> = Vec::new();
    // (shift, combined_cost, vel_err, total_abs_shift)
    let mut residuals: Vec<(i64, f32, f32, i64)> = Vec::new();
    // (s0, s1, combined_cost, vel_err) for 2-car joint search (`others.len() == 1`).
    let mut joint_residuals: Vec<(i64, i64, f32, f32)> = Vec::new();
    let mut ball_prefix: Vec<BallState> = Vec::new();

    for contact in &contacts {
        let Contact {
            frame_a: fa,
            frame_b: fb,
            hit_tick,
            tick_a,
            tick_b,
            player,
        } = *contact;
        summary.contacts += 1;
        let Some(sim_player) = simulation.players.get(player) else {
            continue;
        };
        // The player's current car (an older car of the same player still in the network is not the one
        // simulated).
        let Some(life) = current_life(fb, &sim_player.key) else {
            continue;
        };
        let Some((g, car_tick, car, car_update)) = find_car_update(life, fa, fb, hit_tick, None)
        else {
            continue;
        };
        let ball_update = |f: usize| frames[f].ball.as_ref().and_then(|b| Update::at(b, f));
        let (Some(ball_a), Some(ball_b)) = (ball_update(fa), ball_update(fb)) else {
            continue;
        };
        if tick_b <= tick_a || tick_b - tick_a > 40 {
            continue;
        }
        let Some((source_tick, exported)) = lookup_exported(player, car_tick, g) else {
            continue;
        };
        let car_state = car_update.apply_to_car(exported);
        let fallback_ctl = fallback_controls(&car.inputs);
        let lookup_ctl = |p: usize, key: i64, fallback: CarControls| -> CarControls {
            if let Some(i) = usize::try_from(key + CTL_BASE)
                .ok()
                .filter(|&i| i < ctl_slots)
            {
                tick_controls.get(p).and_then(|v| v[i]).unwrap_or(fallback)
            } else {
                tick_controls_oob
                    .get(p)
                    .and_then(|m| m.get(&key).copied())
                    .unwrap_or(fallback)
            }
        };
        // Collect any other non-demoed cars near the ball during [fa, fb] for multi-car contacts.
        others.clear();
        for (q, other_sim) in simulation.players.iter().enumerate() {
            if q == player {
                continue;
            }
            let near_ball = |f: usize, ball_pos: Vec3A| {
                states
                    .get(f)
                    .and_then(|(_, cars)| cars.get(q))
                    .is_some_and(|c| {
                        !c.is_demoed && (c.phys.pos - ball_pos).length() < NEAR_CAR_RADIUS
                    })
            };
            if !near_ball(fa, ball_a.pos) && !near_ball(fb, ball_b.pos) {
                continue;
            }
            let Some(other_life) = current_life(fb, &other_sim.key) else {
                continue;
            };
            let Some((gq, other_tick, oc, oc_upd)) =
                find_car_update(other_life, fa, fb, hit_tick, Some(tick_b))
            else {
                continue;
            };
            let Some((other_src_tick, other_exp)) = lookup_exported(q, other_tick, gq) else {
                continue;
            };
            others.push(OtherCar {
                player: q,
                life: other_life,
                frame_g: gq,
                hitbox: other_sim.hitbox,
                same_team: other_sim.team == sim_player.team,
                car_tick: other_tick,
                source_tick: other_src_tick,
                exported_last_extra_hit_tick: other_exp.last_extra_hit_tick,
                car_state: oc_upd.apply_to_car(other_exp),
                fallback_controls: fallback_controls(&oc.inputs),
            });
        }
        // Where the ball waits while the car runs alone: out of reach (a car on the ceiling would touch it
        // at the centre).
        let mut parked = BallState::default();
        parked.phys.pos = Vec3A::new(0.0, 0.0, 1800.0);
        if (car_state.phys.pos - parked.phys.pos).length() < 600.0
            || others
                .iter()
                .any(|o| (o.car_state.phys.pos - parked.phys.pos).length() < 600.0)
        {
            parked.phys.pos = Vec3A::new(3000.0, 4000.0, 300.0);
        }
        residuals.clear();
        joint_residuals.clear();
        if !others.is_empty() {
            multi_key.clear();
            multi_key.push((sim_player.hitbox, true));
            multi_key.extend(others.iter().map(|o| (o.hitbox, o.same_team)));
            local_players.clear();
            local_players.push(player);
            local_players.extend(others.iter().map(|o| o.player));
            let ma = cached_multi_arena(&mut multi_arenas, &multi_key, GameMode::Soccar);
            // Place waiting cars in the opposite Y half from play so the `250 * (k + 1)` X-spread
            // stays inside the arena and well clear of the ball and `NEAR_CAR_RADIUS` cars.
            let sy = if ball_a.pos.y + ball_b.pos.y < 0.0 {
                1.0
            } else {
                -1.0
            };
            let mut parked_car = CarState::default();
            parked_car.phys.pos = Vec3A::new(3200.0 * sy, 4200.0 * sy, 1600.0);
            let eval_multi = |ma: &mut Arena, s0: i64, s1: i64| -> Option<(f32, f32)> {
                let tick_c = car_tick + s0;
                if tick_c >= tick_b {
                    return None;
                }
                let mut t_start = tick_a.min(tick_c);
                for (k, o) in others.iter().enumerate() {
                    let ot = o.car_tick + if k == 0 { s1 } else { 0 };
                    if ot >= tick_b {
                        return None;
                    }
                    t_start = t_start.min(ot);
                }
                if tick_b - t_start > 64 {
                    return None;
                }
                ma.clear_persistent_manifolds();
                for ci in 0..=others.len() {
                    ma.reset_car_transient_contacts(ci);
                }
                if t_start < tick_a {
                    ma.set_ball_state(parked);
                }
                if t_start < tick_c {
                    ma.seed_car_state(0, parked_car);
                }
                for (k, o) in others.iter().enumerate() {
                    let ot = o.car_tick + if k == 0 { s1 } else { 0 };
                    if t_start < ot {
                        let mut pc = parked_car;
                        let dir = if pc.phys.pos.x > 0.0 { -1.0 } else { 1.0 };
                        pc.phys.pos.x += 250.0 * (k as f32 + 1.0) * dir;
                        ma.seed_car_state(k + 1, pc);
                    }
                }
                let seed_local = |ma: &mut Arena,
                                  idx: usize,
                                  mut cs: CarState,
                                  exported_hit: Option<u64>,
                                  src_tick: u64| {
                    cs.last_extra_hit_tick =
                        rebased_extra_hit_tick(exported_hit, src_tick, ma.tick_count());
                    remap_bump_cooldown(&mut cs, &local_players);
                    ma.seed_car_state(idx, cs);
                    ma.refresh_car_sticky_gate(idx);
                };
                for t in t_start..tick_b {
                    if t == tick_a {
                        ma.set_ball_state(ball_a.ball());
                    }
                    if t == tick_c {
                        seed_local(ma, 0, car_state, exported.last_extra_hit_tick, source_tick);
                    }
                    for (k, o) in others.iter().enumerate() {
                        let ot = o.car_tick + if k == 0 { s1 } else { 0 };
                        if t == ot {
                            seed_local(
                                ma,
                                k + 1,
                                o.car_state,
                                o.exported_last_extra_hit_tick,
                                o.source_tick,
                            );
                        }
                    }
                    ma.set_car_controls(
                        0,
                        if t >= tick_c {
                            lookup_ctl(player, t - s0, fallback_ctl)
                        } else {
                            CarControls::default()
                        },
                    );
                    for (k, o) in others.iter().enumerate() {
                        let os = if k == 0 { s1 } else { 0 };
                        let ot = o.car_tick + os;
                        ma.set_car_controls(
                            k + 1,
                            if t >= ot {
                                lookup_ctl(o.player, t - os, o.fallback_controls)
                            } else {
                                CarControls::default()
                            },
                        );
                    }
                    ma.step_tick();
                }
                ball_contact_residual(ma.get_ball_state(), ball_b)
            };
            let Some((unshifted_cost, unshifted_vel)) = eval_multi(ma, 0, 0) else {
                continue;
            };
            if can_early_exit_unshifted(unshifted_cost) {
                residuals.push((0, unshifted_cost, unshifted_vel, 0));
            } else if others.len() == 1 {
                for s0 in -2..=2 {
                    for s1 in -2..=2 {
                        if s0 == 0 && s1 == 0 {
                            residuals.push((0, unshifted_cost, unshifted_vel, 0));
                            joint_residuals.push((0, 0, unshifted_cost, unshifted_vel));
                        } else if let Some((cost, vel_err)) = eval_multi(ma, s0, s1) {
                            residuals.push((s0, cost, vel_err, s0.abs() + s1.abs()));
                            joint_residuals.push((s0, s1, cost, vel_err));
                        }
                    }
                }
            } else {
                for s0 in SHIFTS {
                    if s0 == 0 {
                        residuals.push((0, unshifted_cost, unshifted_vel, 0));
                    } else if let Some((cost, vel_err)) = eval_multi(ma, s0, 0) {
                        residuals.push((s0, cost, vel_err, s0.abs()));
                    }
                }
            }
        } else {
            if car_tick >= tick_b {
                continue;
            }
            let arena = single_arenas.entry(sim_player.hitbox).or_insert_with(|| {
                make_warmed_arena(GameMode::Soccar, &[(sim_player.hitbox, true)])
            });
            let eval_single =
                |arena: &mut Arena, ball_prefix: &[BallState], shift: i64| -> Option<(f32, f32)> {
                    let tick_c = car_tick + shift;
                    if tick_c >= tick_b {
                        return None;
                    }
                    let ctl_at =
                        |t: i64| -> CarControls { lookup_ctl(player, t - shift, fallback_ctl) };
                    arena.clear_persistent_manifolds();
                    arena.reset_car_transient_contacts(0);
                    // The earlier body runs alone until the later one starts.
                    arena.set_ball_state(if tick_a <= tick_c {
                        ball_prefix[(tick_c - tick_a) as usize]
                    } else {
                        parked
                    });
                    let mut cs = car_state;
                    cs.last_extra_hit_tick = rebased_extra_hit_tick(
                        exported.last_extra_hit_tick,
                        source_tick,
                        arena.tick_count(),
                    );
                    arena.seed_car_state(0, cs);
                    arena.refresh_car_sticky_gate(0);
                    if tick_a > tick_c {
                        for t in tick_c..tick_a {
                            arena.set_car_controls(0, ctl_at(t));
                            arena.step_tick();
                        }
                        arena.set_ball_state(ball_a.ball());
                    }
                    for t in tick_a.max(tick_c)..tick_b {
                        arena.set_car_controls(0, ctl_at(t));
                        arena.step_tick();
                    }
                    ball_contact_residual(arena.get_ball_state(), ball_b)
                };
            ball_prefix.clear();
            ensure_ball_prefix(&mut ball_arena, &mut ball_prefix, ball_a, tick_a, car_tick);
            let Some((unshifted_cost, unshifted_vel)) = eval_single(arena, &ball_prefix, 0) else {
                continue;
            };
            if can_early_exit_unshifted(unshifted_cost) {
                residuals.push((0, unshifted_cost, unshifted_vel, 0));
            } else {
                let max_tick_c = (car_tick + *SHIFTS.end()).min(tick_b - 1);
                ensure_ball_prefix(
                    &mut ball_arena,
                    &mut ball_prefix,
                    ball_a,
                    tick_a,
                    max_tick_c,
                );
                for shift in SHIFTS {
                    if shift == 0 {
                        residuals.push((0, unshifted_cost, unshifted_vel, 0));
                    } else if let Some((cost, vel_err)) = eval_single(arena, &ball_prefix, shift) {
                        residuals.push((shift, cost, vel_err, shift.abs()));
                    }
                }
            }
        }
        summary.fitted += 1;
        // Only vote on a ball run when both pre-hit and post-hit ball updates share that run (shifting it
        // preserves `tick_b - tick_a`).
        let ball_run = match (
            ticks.ball_run_of.get(fa).copied().flatten(),
            ticks.ball_run_of.get(fb).copied().flatten(),
        ) {
            (Some(ra), Some(rb)) if ra == rb => Some(ra),
            _ => None,
        };
        if let Some((chosen, best_vel, gain)) = select_contact_shift(&residuals) {
            let car_run = ticks.car_run_of.get(&(life, FrameIndex(g as u32))).copied();
            contact_votes.push(ContactVote {
                car_run,
                ball_run,
                vote_ball: true,
                life,
                frame_g: g,
                car_tick,
                shift: chosen,
                best_vel,
                gain,
            });
            if chosen != 0 {
                summary.shifted += 1;
                *summary.shifts.entry(chosen).or_default() += 1;
            }
        }
        if others.len() == 1 && !joint_residuals.is_empty() {
            let other = &others[0];
            let other_already_primary = contacts
                .iter()
                .any(|c| c.frame_a == fa && c.frame_b == fb && c.player == other.player);
            if !other_already_primary
                && let Some((chosen_s1, best_vel, gain)) =
                    select_secondary_contact_shift(&joint_residuals)
            {
                let other_car_run = ticks
                    .car_run_of
                    .get(&(other.life, FrameIndex(other.frame_g as u32)))
                    .copied();
                contact_votes.push(ContactVote {
                    car_run: other_car_run,
                    ball_run,
                    vote_ball: false,
                    life: other.life,
                    frame_g: other.frame_g,
                    car_tick: other.car_tick,
                    shift: chosen_s1,
                    best_vel,
                    gain,
                });
            }
        }
    }

    let move_car_run = |aligned: &mut UpdateTicks,
                        car_run_delta: &mut [i64],
                        moved_frames: &mut BTreeSet<FrameIndex>,
                        summary: &mut AlignmentSummary,
                        index: usize,
                        new_start: i64| {
        let run = &mut aligned.car_runs[index];
        car_run_delta[index] += new_start - run.start;
        summary.moved_runs += 1;
        let life = run.life;
        for &(frame, k) in &run.entries {
            if aligned.car_run_of.get(&(life, frame)) == Some(&index) {
                aligned
                    .cars
                    .insert((life, frame), before_at(frame.get(), new_start + k));
            }
            moved_frames.insert(frame);
        }
        run.start = new_start;
    };
    let move_ball_run = |aligned: &mut UpdateTicks,
                         ball_run_delta: &mut [i64],
                         summary: &mut AlignmentSummary,
                         index: usize,
                         new_start: i64| {
        let run = &mut aligned.ball_runs[index];
        ball_run_delta[index] += new_start - run.start;
        summary.moved_runs += 1;
        for &(frame, k) in &run.entries {
            if aligned.ball_run_of.get(frame.get()).copied().flatten() == Some(index) {
                aligned.ball[frame.get()] = Some(before_at(frame.get(), new_start + k));
            }
        }
        run.start = new_start;
    };

    // Stage 1: move car runs whose contact votes reach >=75% consensus within 1 tick of their median.
    let mut car_votes: BTreeMap<usize, Vec<i64>> = BTreeMap::new();
    for v in &contact_votes {
        if let Some(run) = v.car_run {
            car_votes.entry(run).or_default().push(v.shift);
        }
    }
    let mut car_run_delta = vec![0i64; aligned.car_runs.len()];
    let mut moved_frames: BTreeSet<FrameIndex> = BTreeSet::new();
    for (index, mut shifts) in car_votes {
        let Some(median) = consensus_median(&mut shifts) else {
            continue;
        };
        let run = &aligned.car_runs[index];
        let start = (run.start + median).clamp(run.lo, run.hi);
        if start == run.start {
            continue;
        }
        move_car_run(
            &mut aligned,
            &mut car_run_delta,
            &mut moved_frames,
            &mut summary,
            index,
            start,
        );
    }

    // Stage 2: move ball runs using the residual shift not already absorbed by Stage 1 car-run moves.
    let mut ball_votes: BTreeMap<usize, Vec<i64>> = BTreeMap::new();
    for v in &contact_votes {
        if v.vote_ball
            && let Some(brun) = v.ball_run
        {
            let car_delta = v.car_run.map_or(0, |ri| car_run_delta[ri]);
            let rem = -(v.shift - car_delta);
            ball_votes.entry(brun).or_default().push(rem);
        }
    }
    let mut ball_run_delta = vec![0i64; aligned.ball_runs.len()];
    for (index, mut shifts) in ball_votes {
        let Some(median) = consensus_median(&mut shifts) else {
            continue;
        };
        let run = &aligned.ball_runs[index];
        let start = (run.start + median).clamp(run.lo, run.hi);
        if start == run.start {
            continue;
        }
        move_ball_run(
            &mut aligned,
            &mut ball_run_delta,
            &mut summary,
            index,
            start,
        );
    }

    // Stage 2b: soft ±1 ball-run resolution for strongly proven contacts blocked only by rounding-pinned
    // `lo == hi` bounds (ultra-sparse <=4% clamped entries so free-flight stays smooth).
    let mut soft_ball_votes: BTreeMap<usize, Vec<(i64, f32, f32)>> = BTreeMap::new();
    for v in &contact_votes {
        if v.vote_ball
            && let Some(brun) = v.ball_run
        {
            let car_delta = v.car_run.map_or(0, |ri| car_run_delta[ri]);
            let ball_delta = ball_run_delta[brun];
            let rem = -(v.shift - car_delta) - ball_delta;
            soft_ball_votes
                .entry(brun)
                .or_default()
                .push((rem, v.best_vel, v.gain));
        }
    }
    for (index, votes) in soft_ball_votes {
        let mut shifts: Vec<i64> = votes.iter().map(|v| v.0).collect();
        let Some(median) = consensus_median(&mut shifts) else {
            continue;
        };
        let has_strong = votes.iter().any(|&(s, vel, gain)| {
            (s - median).abs() <= 1 && vel <= SOFT_MAX_VEL && gain >= SOFT_MIN_GAIN
        });
        if !has_strong {
            continue;
        }
        let step = median.signum();
        let run = &aligned.ball_runs[index];
        let cand = run.start + step;
        let n = run.entries.len();
        let base_s = run_boundary_stats(&run.entries, run.start, real_tick, window);
        let cand_s = run_boundary_stats(&run.entries, cand, real_tick, window);
        if cand_s.max_over > 1
            || cand_s.min_rlag < MIN_SOFT_REAL_LAG
            || cand_s.oob * 25 > n
            || cand_s.viol > base_s.viol + 0.05 * n as f64
        {
            continue;
        }
        move_ball_run(&mut aligned, &mut ball_run_delta, &mut summary, index, cand);
    }

    // Stage 2c: soft ±1 car-run resolution for remaining strongly proven contacts where the ball run could
    // not absorb the shift and the car run has sparse over-bound entries on multi-tick frames.
    let mut soft_car_votes: BTreeMap<usize, Vec<(i64, f32, f32)>> = BTreeMap::new();
    for v in &contact_votes {
        if let Some(crun) = v.car_run {
            let car_delta = car_run_delta[crun];
            let ball_delta = v.ball_run.map_or(0, |bi| ball_run_delta[bi]);
            let rem = v.shift - car_delta + ball_delta;
            soft_car_votes
                .entry(crun)
                .or_default()
                .push((rem, v.best_vel, v.gain));
        }
    }
    for (index, votes) in soft_car_votes {
        let mut shifts: Vec<i64> = votes.iter().map(|v| v.0).collect();
        let Some(median) = consensus_median(&mut shifts) else {
            continue;
        };
        let has_strong = votes.iter().any(|&(s, vel, gain)| {
            (s - median).abs() <= 1 && vel <= SOFT_MAX_VEL && gain >= SOFT_MIN_GAIN
        });
        if !has_strong {
            continue;
        }
        let step = median.signum();
        let run = &aligned.car_runs[index];
        // Skip 120 Hz runs (`gap <= 1`) where a 1-tick clamp distorts inter-update spacing.
        let multi_tick = run.entries.iter().all(|&(fr, _)| {
            let f = fr.get();
            f == 0 || timeline(f) - timeline(f - 1) >= 2
        });
        if !multi_tick {
            continue;
        }
        let cand = run.start + step;
        let n = run.entries.len();
        let base_s = run_boundary_stats(&run.entries, run.start, real_tick, window);
        let cand_s = run_boundary_stats(&run.entries, cand, real_tick, window);
        if cand_s.max_over > 1
            || cand_s.min_rlag < MIN_SOFT_REAL_LAG
            || !(cand_s.oob * 16 <= n || (n >= 8 && cand_s.oob <= 1))
            || cand_s.viol > base_s.viol + 0.15 * n as f64
        {
            continue;
        }
        move_car_run(
            &mut aligned,
            &mut car_run_delta,
            &mut moved_frames,
            &mut summary,
            index,
            cand,
        );
    }

    // Stage 3: place unchained pre-hit car updates directly within their frame's legal window.
    for v in &contact_votes {
        if v.car_run.is_some() || v.shift == 0 {
            continue;
        }
        let ball_delta = v.ball_run.map_or(0, |bi| ball_run_delta[bi]);
        let rem = v.shift + ball_delta;
        if rem == 0 {
            continue;
        }
        let g = v.frame_g;
        let gap = (timeline(g) - timeline(g.saturating_sub(1))).max(0);
        let new_before = timeline(g) - (v.car_tick + rem);
        if (0..=gap).contains(&new_before) {
            let fi = FrameIndex(g as u32);
            aligned.cars.insert((v.life, fi), new_before as u32);
            moved_frames.insert(fi);
        }
    }

    // The frame's median over its car updates (for a car without a tick of its own) follows the moved runs.
    let mut per_frame: BTreeMap<FrameIndex, Vec<u32>> = BTreeMap::new();
    for (&(_, frame), &before) in &aligned.cars {
        if moved_frames.contains(&frame) {
            per_frame.entry(frame).or_default().push(before);
        }
    }
    for (frame, mut values) in per_frame {
        values.sort_unstable();
        aligned.car_median[frame.get()] = Some(values[values.len() / 2]);
    }
    Ok((aligned, summary))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clamp_before_bounds_lag_to_frame_gap() {
        assert_eq!(clamp_before(20, Some(16), 15), 4);
        assert_eq!(clamp_before(20, Some(16), 18), 2);
        assert_eq!(clamp_before(20, Some(16), 21), 0);
        assert_eq!(clamp_before(4, None, 0), 4);
    }

    #[test]
    fn run_boundary_stats_counts_oob_and_min_rlag() {
        let entries = vec![
            (FrameIndex(1), 0),
            (FrameIndex(2), 4),
            (FrameIndex(3), 7),
            (FrameIndex(4), 12),
        ];
        // Real ticks slightly above multiples of 4: frame 3 at 12.4 rounds to 12.
        let real_tick = |f: usize| 4.0 * f as f64 + if f == 3 { 0.4 } else { 0.0 };
        let window = |f: usize| {
            if f == 0 {
                4.0
            } else {
                real_tick(f) - real_tick(f - 1)
            }
        };
        // At start = 2: ticks are 2, 6, 9, 14 -> lags 2, 2, 3, 2 (all in bounds).
        let s0 = run_boundary_stats(&entries, 2, real_tick, window);
        assert_eq!(s0.oob, 0);
        assert_eq!(s0.max_over, 0);
        assert!(s0.min_rlag >= 2.0);
        // At start = 5: frames 1, 2, 4 land 1 tick past their frame (lag = -1, rlag = -1.0).
        let s1 = run_boundary_stats(&entries, 5, real_tick, window);
        assert_eq!(s1.oob, 3);
        assert_eq!(s1.max_over, 1);
        assert!((s1.min_rlag - (-1.0)).abs() < 1e-6);
    }

    #[test]
    fn can_early_exit_unshifted_respects_tie_and_finiteness() {
        assert!(can_early_exit_unshifted(0.0));
        assert!(can_early_exit_unshifted(TIE - 0.5));
        assert!(can_early_exit_unshifted(TIE));
        assert!(!can_early_exit_unshifted(TIE + 0.001));
        assert!(!can_early_exit_unshifted(MAX_RESIDUAL));
        assert!(!can_early_exit_unshifted(f32::NAN));
        assert!(!can_early_exit_unshifted(f32::INFINITY));
        assert!(!can_early_exit_unshifted(f32::NEG_INFINITY));
    }

    #[test]
    fn select_contact_shift_compares_against_best_s0_zero() {
        // Case 1: s1 alone fixes the residual; s0 stays 0 with gain 0.0 (< SOFT_MIN_GAIN).
        let c1 = select_contact_shift(&[(0, 300.0, 200.0, 0), (0, 5.0, 3.0, 1)]);
        assert_eq!(c1, Some((0, 3.0, 0.0)));
        assert!(c1.is_some_and(|(_, _, gain)| gain < SOFT_MIN_GAIN));

        // Case 2: marginal gain beyond best s0 == 0 (18 - 7 = 11) < MIN_IMPROVEMENT (30).
        let c2 =
            select_contact_shift(&[(0, 300.0, 200.0, 0), (0, 18.0, 10.0, 1), (-1, 7.0, 4.0, 2)]);
        assert_eq!(c2, None);

        // Case 3: shifting s0 beats best s0 == 0 by 250 - 5 = 245 >= MIN_IMPROVEMENT.
        let c3 = select_contact_shift(&[
            (0, 300.0, 200.0, 0),
            (0, 250.0, 150.0, 1),
            (-1, 5.0, 3.0, 2),
        ]);
        assert_eq!(c3, Some((-1, 3.0, 245.0)));

        // Missing unshifted (0, 0) entry and excessive velocity residual both abstain.
        assert_eq!(select_contact_shift(&[(0, 5.0, 3.0, 1)]), None);
        assert_eq!(
            select_contact_shift(&[(0, 300.0, 200.0, 0), (-1, 120.0, MAX_RESIDUAL + 1.0, 1)]),
            None
        );
    }

    #[test]
    fn select_secondary_contact_shift_isolates_s1_from_s0() {
        // 1. Primary car `s0 = -1` alone fixes the residual; `s1` has no effect -> abstain so `s0`
        //    never leaks into `s1` and non-touching cars never dilute `p1`'s real votes with `0`.
        let mut s0_only = Vec::new();
        for s0 in -2..=2 {
            for s1 in -2..=2 {
                let (cost, vel) = if s0 == -1 { (4.0, 2.0) } else { (260.0, 180.0) };
                s0_only.push((s0, s1, cost, vel));
            }
        }
        assert_eq!(select_secondary_contact_shift(&s0_only), None);

        // 2. `p1` only grazes on one wrong shift (`s1 = +1`), identical across `s1 <= 0`, or
        //    is boundary-censored on one side -> abstain.
        let one_sided = [(0, -1, 15.0, 8.0), (0, 0, 15.0, 8.0), (0, 1, 190.0, 140.0)];
        assert_eq!(select_secondary_contact_shift(&one_sided), None);
        assert_eq!(
            select_secondary_contact_shift(&[(0, 0, 12.0, 6.0), (0, 1, 200.0, 120.0)]),
            None
        );

        // 3. `p1` strictly pins `s1 = 0` against both `-1` and `+1` -> confirms `0` vote.
        let pinned_zero = [(0, -1, 60.0, 40.0), (0, 0, 12.0, 6.0), (0, 1, 75.0, 50.0)];
        assert_eq!(
            select_secondary_contact_shift(&pinned_zero),
            Some((0, 6.0, 0.0))
        );

        // 4. Secondary car `s1 = -1` alone fixes a 50/50 while `s0 = 0` stays unshifted.
        let s1_only: [(i64, i64, f32, f32); 4] = [
            (0, 0, 280.0, 190.0),
            (-1, 0, 250.0, 170.0),
            (0, -1, 6.0, 3.0),
            (-1, -1, 200.0, 140.0),
        ];
        let p0_proj: Vec<_> = s1_only
            .iter()
            .map(|&(s0, s1, c, v)| (s0, c, v, s0.abs() + s1.abs()))
            .collect();
        assert_eq!(select_contact_shift(&p0_proj), Some((0, 3.0, 0.0)));
        assert_eq!(
            select_secondary_contact_shift(&s1_only),
            Some((-1, 3.0, 244.0))
        );

        // 5. True 2-car 50/50 needing both `s0 = -1` and `s1 = +2`.
        let both_shift: [(i64, i64, f32, f32); 4] = [
            (0, 0, 320.0, 220.0),
            (0, 2, 210.0, 150.0),
            (-1, 0, 195.0, 130.0),
            (-1, 2, 8.0, 4.0),
        ];
        let both_p0: Vec<_> = both_shift
            .iter()
            .map(|&(s0, s1, c, v)| (s0, c, v, s0.abs() + s1.abs()))
            .collect();
        assert_eq!(select_contact_shift(&both_p0), Some((-1, 4.0, 202.0)));
        assert_eq!(
            select_secondary_contact_shift(&both_shift),
            Some((2, 4.0, 187.0))
        );

        // 6. Ambiguous gain (< MIN_IMPROVEMENT), missing (0, 0), and excessive vel_err abstain.
        assert_eq!(
            select_secondary_contact_shift(&[(0, 0, 40.0, 20.0), (0, 1, 20.0, 10.0)]),
            None
        );
        assert_eq!(select_secondary_contact_shift(&[(0, 1, 5.0, 2.0)]), None);
        assert_eq!(
            select_secondary_contact_shift(&[
                (0, 0, 300.0, 200.0),
                (0, 1, 130.0, MAX_RESIDUAL + 1.0),
            ]),
            None
        );
    }

    #[test]
    fn ball_contact_residual_includes_spin_only_when_observed() {
        let mut end_ball = BallState::default();
        end_ball.phys.pos = Vec3A::new(10.0, 0.0, 200.0);
        end_ball.phys.vel = Vec3A::new(1000.0, 0.0, 0.0);
        end_ball.phys.ang_vel = Vec3A::new(0.0, 4.0, 0.0);

        let with_ang = Update {
            pos: Vec3A::new(11.0, 0.0, 200.0),
            vel: Vec3A::new(1005.0, 0.0, 0.0),
            rot: Mat3A::IDENTITY,
            ang: Vec3A::new(0.0, 1.0, 0.0),
            has_ang: true,
        };
        let (cost_with, vel_with) = ball_contact_residual(&end_ball, with_ang).unwrap();
        assert!((vel_with - 5.0).abs() < 1e-4);
        assert!((cost_with - (5.0 + POS_WEIGHT * 1.0 + ANG_WEIGHT * 3.0)).abs() < 1e-4);

        let without_ang = Update {
            has_ang: false,
            ..with_ang
        };
        let (cost_without, vel_without) = ball_contact_residual(&end_ball, without_ang).unwrap();
        assert!((vel_without - 5.0).abs() < 1e-4);
        assert!((cost_without - (5.0 + POS_WEIGHT * 1.0)).abs() < 1e-4);
    }

    #[test]
    fn remap_bump_cooldown_maps_present_clears_absent_and_keeps_none() {
        let local_players = [4usize, 1, 7];

        // Present victim remaps to local arena index and preserves cooldown timer.
        let mut present = CarState::default();
        present.bump_cooldown_victim = Some(7);
        present.bump_cooldown_timer = 0.25;
        remap_bump_cooldown(&mut present, &local_players);
        assert_eq!(present.bump_cooldown_victim, Some(2));
        assert_eq!(present.bump_cooldown_timer, 0.25);

        // Primary player remaps to local index 0 when targeted by another car.
        let mut hit_primary = CarState::default();
        hit_primary.bump_cooldown_victim = Some(4);
        hit_primary.bump_cooldown_timer = 0.25;
        remap_bump_cooldown(&mut hit_primary, &local_players);
        assert_eq!(hit_primary.bump_cooldown_victim, Some(0));
        assert_eq!(hit_primary.bump_cooldown_timer, 0.25);

        // Absent victim clears both victim and timer so timer > 0 with None does not block all cars.
        let mut absent = CarState::default();
        absent.bump_cooldown_victim = Some(3);
        absent.bump_cooldown_timer = 0.25;
        remap_bump_cooldown(&mut absent, &local_players);
        assert_eq!(absent.bump_cooldown_victim, None);
        assert_eq!(absent.bump_cooldown_timer, 0.0);

        // Existing None is left untouched.
        let mut none_victim = CarState::default();
        none_victim.bump_cooldown_victim = None;
        none_victim.bump_cooldown_timer = 0.125;
        remap_bump_cooldown(&mut none_victim, &local_players);
        assert_eq!(none_victim.bump_cooldown_victim, None);
        assert_eq!(none_victim.bump_cooldown_timer, 0.125);
    }

    #[test]
    fn warmed_cached_multi_arena_preserves_extra_hit_age() {
        let soccar_cfg = make_light_arena_config(GameMode::Soccar);
        assert!(!soccar_cfg.mutators.boost_pads_enabled);
        assert_eq!(soccar_cfg.custom_boost_pads.as_ref().map(Vec::len), Some(1));

        let mut cache: HashMap<Vec<(Hitbox, bool)>, Arena> = HashMap::new();
        let key = [
            (Hitbox::Octane, true),
            (Hitbox::Dominus, false),
            (Hitbox::Octane, true),
        ];
        let ma = cached_multi_arena(&mut cache, &key, GameMode::TheVoid);
        assert_eq!(ma.num_cars(), 3);
        assert_eq!(ma.get_car_info(0).team, rocketsim::Team::Blue);
        assert_eq!(ma.get_car_info(1).team, rocketsim::Team::Orange);
        assert_eq!(ma.get_car_info(2).team, rocketsim::Team::Blue);
        assert!(ma.tick_count() >= crate::restore::EXTRA_HIT_WARMUP_TICKS);

        let source_tick = 1_000u64;
        for car_idx in 0..key.len() {
            for age in [0u64, 1, 12, 24] {
                let now = ma.tick_count();
                let rebased = rebased_extra_hit_tick(Some(source_tick - age), source_tick, now);
                assert_eq!(
                    rebased,
                    Some(now - age),
                    "car {car_idx} age {age} underflowed"
                );
                let mut cs = CarState::default();
                cs.last_extra_hit_tick = rebased;
                ma.seed_car_state(car_idx, cs);
                assert_eq!(
                    ma.get_car_state(car_idx).last_extra_hit_tick,
                    Some(now - age)
                );
            }
            assert_eq!(
                rebased_extra_hit_tick(None, source_tick, ma.tick_count()),
                None
            );
            assert_eq!(
                rebased_extra_hit_tick(Some(source_tick + 1), source_tick, ma.tick_count()),
                None
            );
        }

        // Cache hit reuses the warmed arena with the same tick_count and avoids duplicate inserts.
        let tick_before = ma.tick_count();
        let ma_again = cached_multi_arena(&mut cache, &key, GameMode::TheVoid);
        assert_eq!(ma_again.tick_count(), tick_before);
        assert_eq!(cache.len(), 1);

        // Same hitboxes with a different relative team layout cache separately with matching teams.
        let alt_key = [
            (Hitbox::Octane, true),
            (Hitbox::Dominus, true),
            (Hitbox::Octane, false),
        ];
        let ma_alt = cached_multi_arena(&mut cache, &alt_key, GameMode::TheVoid);
        assert_eq!(ma_alt.get_car_info(0).team, rocketsim::Team::Blue);
        assert_eq!(ma_alt.get_car_info(1).team, rocketsim::Team::Blue);
        assert_eq!(ma_alt.get_car_info(2).team, rocketsim::Team::Orange);
        assert_eq!(cache.len(), 2);
    }

    #[test]
    fn ensure_ball_prefix_matches_individual_ball_arena_steps() {
        let mut ball_arena = Arena::new_with_config(make_light_arena_config(GameMode::TheVoid));
        let mut ref_arena = Arena::new_with_config(make_light_arena_config(GameMode::TheVoid));
        let ball_a = Update {
            pos: Vec3A::new(100.0, -200.0, 500.0),
            vel: Vec3A::new(600.0, 300.0, 400.0),
            rot: Mat3A::IDENTITY,
            ang: Vec3A::new(1.0, -0.5, 0.25),
            has_ang: true,
        };
        let mut prefix = Vec::new();
        // Extend incrementally to tick_a + 3 (as on shift = 0), then extend to tick_a + 6.
        ensure_ball_prefix(&mut ball_arena, &mut prefix, ball_a, 100, 103);
        assert_eq!(prefix.len(), 4);
        ensure_ball_prefix(&mut ball_arena, &mut prefix, ball_a, 100, 106);
        assert_eq!(prefix.len(), 7);
        for (steps, cached) in prefix.iter().enumerate() {
            ref_arena.clear_persistent_manifolds();
            ref_arena.set_ball_state(ball_a.ball());
            for _ in 0..steps {
                ref_arena.step_tick();
            }
            let expected = ref_arena.get_ball_state();
            assert_eq!(
                cached.phys.pos.to_array().map(f32::to_bits),
                expected.phys.pos.to_array().map(f32::to_bits),
                "pos mismatch at step {steps}"
            );
            assert_eq!(
                cached.phys.vel.to_array().map(f32::to_bits),
                expected.phys.vel.to_array().map(f32::to_bits),
                "vel mismatch at step {steps}"
            );
        }
    }
}
