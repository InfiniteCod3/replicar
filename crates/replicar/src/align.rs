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
    Arena, ArenaConfig, ArenaMemWeightMode, BallState, CarControls, CarState, GameMode,
};

use crate::annotate::{Annotator, ball_intervals};
use crate::decode::{CarLife, NetworkBody, NetworkReplay};
use crate::hitbox::Hitbox;
use crate::infer::{FittedInference, InferenceOptions};
use crate::simulate::{SimulationOptions, simulate};
use crate::update_ticks::{UpdateTicks, Withheld, quaternion};
use crate::{Error, Meshes};

/// Shifts tried, in ticks the car update is later (+) or earlier (-) than its update tick says.
const SHIFTS: std::ops::RangeInclusive<i64> = -3..=3;
/// A shift is kept only when it lowers the ball residual (`vel + POS_WEIGHT * pos`) by at least this.
const MIN_IMPROVEMENT: f32 = 30.0;
/// The best shift must reproduce the ball's velocity this closely (UU/s) to be believed.
const MAX_RESIDUAL: f32 = 100.0;
/// Weight (UU/s per UU) on post-hit ball position residual so straight-on hits break velocity ties.
const POS_WEIGHT: f32 = 8.0;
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
}

impl Update {
    /// The update of `body` at `frame`, with position, velocity and rotation; a missing angular velocity is
    /// zero.
    fn at(body: &NetworkBody, frame: usize) -> Option<Self> {
        let at = |f: FrameIndex| f.get() == frame;
        let pos = body.position.as_ref().filter(|v| at(v.frame))?.value;
        let vel = body.linear_velocity.as_ref().filter(|v| at(v.frame))?.value;
        let rot = body.rotation.as_ref().filter(|v| at(v.frame))?.value;
        let ang = body
            .angular_velocity_raw
            .as_ref()
            .filter(|v| at(v.frame))
            .map_or([0.0; 3], |v| v.value);
        Some(Self {
            pos: Vec3A::from(pos),
            vel: Vec3A::from(vel),
            rot: Mat3A::from_quat(quaternion(rot)?),
            ang: Vec3A::from(ang) * 0.01,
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

/// `ticks` with the car updates before ball contacts moved by their fitted shifts. A lag-free replay (every
/// car update at its frame's tick) is returned unchanged. RocketSim's meshes must be loaded.
pub fn align_contacts(
    network: &NetworkReplay,
    ticks: &UpdateTicks,
    meshes: &Meshes,
    inference: InferenceOptions,
    options: &SimulationOptions,
) -> Result<(UpdateTicks, AlignmentSummary), Error> {
    let mut aligned = ticks.clone();
    let mut summary = AlignmentSummary::default();
    if ticks.cars.values().all(|&t| t == 0) {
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
    let first_t = f64::from(network.frames.first().map_or(0.0, |f| f.time));
    let last_t = f64::from(network.frames.last().map_or(0.0, |f| f.time));
    let ctl_slots =
        (((last_t - first_t) * 120.0).round() as i64 + CTL_BASE + 256).max(256) as usize;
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

    let frames = &network.frames;
    let first_time = f64::from(frames.first().map_or(0.0, |f| f.time));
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
        clamp_before(timeline(f), f.checked_sub(1).map(&timeline), server_tick)
    };
    let make_light_soccar = || {
        let mut cfg = ArenaConfig::new(GameMode::Soccar);
        cfg.mem_weight_mode = ArenaMemWeightMode::Balanced;
        cfg
    };
    let mut ball_arena = Arena::new_with_config(make_light_soccar());
    // One scratch arena, its car rebuilt when the hitbox changes; its tick count carries over.
    let mut arena = Arena::new_with_config(make_light_soccar());
    arena.add_car(rocketsim::Team::Blue, Hitbox::Octane.config());
    let mut arena_hitbox = Hitbox::Octane;

    struct ContactVote {
        car_run: Option<usize>,
        ball_run: Option<usize>,
        life: CarLife,
        frame_g: usize,
        car_tick: i64,
        shift: i64,
        best_vel: f32,
        gain: f32,
    }
    let mut contact_votes: Vec<ContactVote> = Vec::new();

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
        let Some(life) = frames[fb]
            .current_cars()
            .into_iter()
            .find(|c| c.player.as_ref() == Some(&sim_player.key))
            .map(|c| c.life)
        else {
            continue;
        };
        // The car's last update before the hit: walk back in ticks (not frames, so 120 Hz replays work too).
        let car_at = |g: usize| frames[g].cars.iter().find(|c| c.life == life);
        let mut found = None;
        let mut g = fb;
        loop {
            if let Some(car) = car_at(g)
                && Update::at(&car.body, g).is_some()
            {
                let gap = (timeline(g) - timeline(g.saturating_sub(1))).max(0) as u32;
                let before = ticks
                    .cars
                    .get(&(life, FrameIndex(g as u32)))
                    .copied()
                    .or(ticks.car_median.get(g).copied().flatten())
                    .unwrap_or(gap / 2);
                let tick = timeline(g) - i64::from(before);
                if tick <= hit_tick + 1 {
                    found = Some((g, tick));
                    break;
                }
            }
            if g == 0 || timeline(fa) - timeline(g) > LOOKBACK_TICKS {
                break;
            }
            g -= 1;
        }
        let Some((g, car_tick)) = found else {
            continue;
        };
        if hit_tick - car_tick > MAX_LEAD_TICKS {
            continue;
        }
        let car = car_at(g).expect("found above");
        let car_update = Update::at(&car.body, g).expect("checked above");
        let ball_update = |f: usize| frames[f].ball.as_ref().and_then(|b| Update::at(b, f));
        let (Some(ball_a), Some(ball_b)) = (ball_update(fa), ball_update(fb)) else {
            continue;
        };
        let (source_tick, exported) = updated_tick_states
            .get(player)
            .and_then(|v| {
                let pos = v.partition_point(|e| e.0 <= car_tick);
                let i = pos.checked_sub(1)?;
                (v[i].0 == car_tick).then_some((v[i].1, v[i].2))
            })
            .or_else(|| {
                let (st, cars) = states.get(g)?;
                Some((*st, *cars.get(player)?))
            })
            .unwrap_or_else(|| (0, CarState::default()));
        if source_tick == 0 && exported.phys.pos == Vec3A::ZERO {
            continue;
        }
        if tick_b <= tick_a || tick_b - tick_a > 40 {
            continue;
        }
        if sim_player.hitbox != arena_hitbox {
            arena = Arena::new_with_config(make_light_soccar());
            arena.add_car(rocketsim::Team::Blue, sim_player.hitbox.config());
            arena_hitbox = sim_player.hitbox;
        }
        if exported.is_demoed {
            continue;
        }
        let mut car_state = exported;
        car_state.last_extra_hit_tick = car_state
            .last_extra_hit_tick
            .and_then(|t| arena.tick_count().checked_sub(source_tick.checked_sub(t)?));
        car_state.phys.pos = car_update.pos;
        car_state.phys.vel = car_update.vel;
        car_state.phys.rot_mat = car_update.rot;
        car_state.phys.ang_vel = car_update.ang;
        let inputs = &car.inputs;
        let fallback_controls = CarControls {
            throttle: inputs.throttle.as_ref().map_or(0.0, |v| v.value),
            steer: inputs.steer.as_ref().map_or(0.0, |v| v.value),
            handbrake: inputs.handbrake.as_ref().is_some_and(|v| v.value),
            boost: inputs
                .boost_active_raw
                .as_ref()
                .is_some_and(|v| v.value % 2 == 1),
            ..CarControls::default()
        };
        let player_controls = tick_controls.get(player);
        let player_controls_oob = tick_controls_oob.get(player);
        // Where the ball waits while the car runs alone: out of reach (a car on the ceiling would touch it
        // at the centre).
        let mut parked = BallState::default();
        parked.phys.pos = Vec3A::new(0.0, 0.0, 1800.0);
        if (car_state.phys.pos - parked.phys.pos).length() < 600.0 {
            parked.phys.pos = Vec3A::new(3000.0, 4000.0, 300.0);
        }
        // (shift, combined_cost, vel_err)
        let mut residuals: Vec<(i64, f32, f32)> = Vec::new();
        for shift in SHIFTS {
            let tick_c = car_tick + shift;
            if tick_c >= tick_b {
                continue;
            }
            let ctl_at = |t: i64| -> CarControls {
                let key = t - shift;
                if let Some(i) = usize::try_from(key + CTL_BASE)
                    .ok()
                    .filter(|&i| i < ctl_slots)
                {
                    player_controls
                        .and_then(|v| v[i])
                        .unwrap_or(fallback_controls)
                } else {
                    player_controls_oob
                        .and_then(|m| m.get(&key).copied())
                        .unwrap_or(fallback_controls)
                }
            };
            arena.clear_persistent_manifolds();
            arena.reset_car_transient_contacts(0);
            // The earlier body runs alone until the later one starts.
            if tick_a <= tick_c {
                ball_arena.set_ball_state(ball_a.ball());
                for _ in tick_a..tick_c {
                    ball_arena.step_tick();
                }
                arena.set_ball_state(*ball_arena.get_ball_state());
                arena.set_car_state_full(0, car_state);
                arena.refresh_car_sticky_gate(0);
            } else {
                arena.set_ball_state(parked);
                arena.set_car_state_full(0, car_state);
                arena.refresh_car_sticky_gate(0);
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
            let end_ball = arena.get_ball_state();
            let vel_err = (end_ball.phys.vel - ball_b.vel).length();
            let pos_err = (end_ball.phys.pos - ball_b.pos).length();
            let cost = vel_err + POS_WEIGHT * pos_err;
            if vel_err.is_finite() && cost.is_finite() {
                residuals.push((shift, cost, vel_err));
            }
        }
        let Some(&(_, unshifted_cost, _)) = residuals.iter().find(|r| r.0 == 0) else {
            continue;
        };
        let Some(&(_, best_cost, best_vel)) = residuals.iter().min_by(|a, b| a.1.total_cmp(&b.1))
        else {
            continue;
        };
        summary.fitted += 1;
        // Only a shift that reproduces the ball's velocity is believed.
        if best_vel > MAX_RESIDUAL {
            continue;
        }
        let car_run = ticks.car_run_of.get(&(life, FrameIndex(g as u32))).copied();
        // Only vote on a ball run when both pre-hit and post-hit ball updates share that run (shifting it
        // preserves `tick_b - tick_a`).
        let ball_run = match (
            ticks.ball_run_of.get(fa).copied().flatten(),
            ticks.ball_run_of.get(fb).copied().flatten(),
        ) {
            (Some(ra), Some(rb)) if ra == rb => Some(ra),
            _ => None,
        };
        let chosen = if unshifted_cost <= best_cost + TIE {
            0
        } else if unshifted_cost - best_cost >= MIN_IMPROVEMENT {
            residuals
                .iter()
                .filter(|r| r.1 <= best_cost + TIE)
                .min_by(|a, b| a.0.abs().cmp(&b.0.abs()).then(a.1.total_cmp(&b.1)))
                .map_or(0, |r| r.0)
        } else {
            // Ambiguous: slightly favors a non-zero shift without meeting MIN_IMPROVEMENT; abstain rather
            // than diluting strong votes with a synthetic 0.
            continue;
        };
        contact_votes.push(ContactVote {
            car_run,
            ball_run,
            life,
            frame_g: g,
            car_tick,
            shift: chosen,
            best_vel,
            gain: unshifted_cost - best_cost,
        });
        if chosen != 0 {
            summary.shifted += 1;
            *summary.shifts.entry(chosen).or_default() += 1;
        }
    }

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
        shifts.sort_unstable();
        let median = shifts[shifts.len() / 2];
        let agree = shifts.iter().filter(|&&s| (s - median).abs() <= 1).count();
        if median == 0 || agree * 4 < shifts.len() * 3 {
            continue;
        }
        let run = &aligned.car_runs[index];
        let start = (run.start + median).clamp(run.lo, run.hi);
        if start == run.start {
            continue;
        }
        car_run_delta[index] = start - run.start;
        summary.moved_runs += 1;
        let (life, entries) = (run.life, run.entries.clone());
        for &(frame, k) in &entries {
            if aligned.car_run_of.get(&(life, frame)) != Some(&index) {
                continue;
            }
            aligned
                .cars
                .insert((life, frame), before_at(frame.get(), start + k));
        }
        aligned.car_runs[index].start = start;
        moved_frames.extend(entries.iter().map(|e| e.0));
    }

    // Stage 2: move ball runs using the residual shift not already absorbed by Stage 1 car-run moves.
    let mut ball_votes: BTreeMap<usize, Vec<i64>> = BTreeMap::new();
    for v in &contact_votes {
        if let Some(brun) = v.ball_run {
            let car_delta = v.car_run.map_or(0, |ri| car_run_delta[ri]);
            let rem = -(v.shift - car_delta);
            ball_votes.entry(brun).or_default().push(rem);
        }
    }
    let mut ball_run_delta = vec![0i64; aligned.ball_runs.len()];
    for (index, mut shifts) in ball_votes {
        shifts.sort_unstable();
        let median = shifts[shifts.len() / 2];
        let agree = shifts.iter().filter(|&&s| (s - median).abs() <= 1).count();
        if median == 0 || agree * 4 < shifts.len() * 3 {
            continue;
        }
        let run = &aligned.ball_runs[index];
        let start = (run.start + median).clamp(run.lo, run.hi);
        if start == run.start {
            continue;
        }
        ball_run_delta[index] = start - run.start;
        summary.moved_runs += 1;
        let entries = run.entries.clone();
        for &(frame, k) in &entries {
            if aligned.ball_run_of.get(frame.get()).copied().flatten() != Some(index) {
                continue;
            }
            aligned.ball[frame.get()] = Some(before_at(frame.get(), start + k));
        }
        aligned.ball_runs[index].start = start;
    }

    // Stage 2b: soft ±1 ball-run resolution for strongly proven contacts blocked only by rounding-pinned
    // `lo == hi` bounds (ultra-sparse <=4% clamped entries so free-flight stays smooth).
    let mut soft_ball_votes: BTreeMap<usize, Vec<(i64, f32, f32)>> = BTreeMap::new();
    for v in &contact_votes {
        if let Some(brun) = v.ball_run {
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
        shifts.sort_unstable();
        let median = shifts[shifts.len() / 2];
        let agree = shifts.iter().filter(|&&s| (s - median).abs() <= 1).count();
        let has_strong = votes.iter().any(|&(s, vel, gain)| {
            (s - median).abs() <= 1 && vel <= SOFT_MAX_VEL && gain >= SOFT_MIN_GAIN
        });
        if median == 0 || agree * 4 < shifts.len() * 3 || !has_strong {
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
        ball_run_delta[index] += step;
        summary.moved_runs += 1;
        let entries = run.entries.clone();
        for &(frame, k) in &entries {
            if aligned.ball_run_of.get(frame.get()).copied().flatten() != Some(index) {
                continue;
            }
            aligned.ball[frame.get()] = Some(before_at(frame.get(), cand + k));
        }
        aligned.ball_runs[index].start = cand;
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
        shifts.sort_unstable();
        let median = shifts[shifts.len() / 2];
        let agree = shifts.iter().filter(|&&s| (s - median).abs() <= 1).count();
        let has_strong = votes.iter().any(|&(s, vel, gain)| {
            (s - median).abs() <= 1 && vel <= SOFT_MAX_VEL && gain >= SOFT_MIN_GAIN
        });
        if median == 0 || agree * 4 < shifts.len() * 3 || !has_strong {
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
        car_run_delta[index] += step;
        summary.moved_runs += 1;
        let (life, entries) = (run.life, run.entries.clone());
        for &(frame, k) in &entries {
            if aligned.car_run_of.get(&(life, frame)) != Some(&index) {
                continue;
            }
            aligned
                .cars
                .insert((life, frame), before_at(frame.get(), cand + k));
        }
        aligned.car_runs[index].start = cand;
        moved_frames.extend(entries.iter().map(|e| e.0));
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
}
