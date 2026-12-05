//! Run bridging (docs/glossary.md): car runs joined where a simulated path fixes the interval between two updates.
//!
//! A client replay's car updates are placed on the timeline by runs of updates whose motion chains them
//! (`update_ticks`); each run is placed on its own, a few ticks off at times, and a run ends at a pair the motion
//! does not chain (a turn, a jump, a landing). On the RLBot LAN client recordings 80% of the misplaced updates
//! miss by the same amount as the update before them: whole runs are off, and joining the runs that belong
//! together places most of them (RESULTS.md, "The client replays' states against the server's"). A first
//! simulation without the expensive fits gives each car's path from an update; where that path meets the car's
//! next update clearly best at one interval, that interval joins the two updates' runs, and the update ticks are
//! inferred again. The ball keeps its first placement: its runs are placed against the cars', and placing them
//! against the joined runs made them worse.

use std::collections::{BTreeMap, HashMap};

use glam::{Mat3A, Vec3A};
use replicar_format::FrameIndex;
use rocketsim::{Arena, ArenaConfig, ArenaMemWeightMode, BallState, GameMode};

use crate::decode::{ActorId, CarLife, GameState, NetworkBody, NetworkReplay};
use crate::infer::{FittedInference, InferenceOptions};
use crate::simulate::{SimulationOptions, simulate};
use crate::update_ticks::{UpdateTicks, Withheld, infer_with_bridges, quaternion};
use crate::{Error, Meshes};

/// Intervals tried, in ticks off the current one.
const OFFSETS: std::ops::RangeInclusive<i64> = -3..=3;
/// The best interval's position error must be under the next best's by this factor.
const RATIO: f32 = 3.0;
/// The car must move at least this fast (UU/s) at both updates: slower, a tick is too little distance to tell.
const MIN_SPEED: f32 = 350.0;
/// Longest interval bridged, in ticks.
const MAX_TICKS: u64 = 60;

/// `ticks` (of a replay that is not lag-free) with the car updates inferred again with the bridged intervals.
/// RocketSim's meshes must be loaded.
pub fn bridge_runs(
    network: &NetworkReplay,
    ticks: &UpdateTicks,
    meshes: &Meshes,
    inference: InferenceOptions,
    options: &SimulationOptions,
) -> Result<UpdateTicks, Error> {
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
    // Each car's simulated position and velocity by strictly-increasing sim tick, and the sim tick each update
    // was applied at.
    let mut paths: HashMap<ActorId, Vec<(u64, Vec3A, Vec3A)>> = HashMap::new();
    let mut applied: HashMap<(ActorId, usize), u64> = HashMap::new();
    simulate(
        network,
        Some(ticks),
        &mut first,
        meshes,
        options.clone(),
        |frame| {
            let now = frame.state.tick_count;
            for tick in &frame.applied_ticks {
                if let Some(actor) = tick.car {
                    applied.insert((actor, frame.index.get()), now.saturating_sub(tick.ticks));
                }
            }
            for record in &frame.ticks {
                for &(actor, player) in &frame.car_players {
                    if let Some(car) = record.cars.get(player.get()) {
                        let path = paths.entry(actor).or_default();
                        let entry = (record.sim_tick, car.phys.pos, car.phys.vel);
                        if let Some(last) = path.last_mut()
                            && last.0 == record.sim_tick
                        {
                            *last = entry;
                        } else if path.last().is_none_or(|last| last.0 < record.sim_tick) {
                            path.push(entry);
                        } else {
                            match path.binary_search_by_key(&record.sim_tick, |e| e.0) {
                                Ok(i) => path[i] = entry,
                                Err(i) => path.insert(i, entry),
                            }
                        }
                    }
                }
            }
        },
    )?;

    // Each car life's position updates, in order.
    let mut updates: BTreeMap<CarLife, Vec<(usize, Vec3A)>> = BTreeMap::new();
    for frame in &network.frames {
        for car in &frame.cars {
            if let Some(position) = car
                .body
                .position
                .as_ref()
                .filter(|p| p.frame == frame.index)
            {
                updates
                    .entry(car.life)
                    .or_default()
                    .push((frame.index.get(), Vec3A::from(position.value)));
            }
        }
    }
    let mut bridges = BTreeMap::new();
    for (life, list) in &updates {
        let Some(path) = paths.get(&life.actor) else {
            continue;
        };
        for pair in list.windows(2) {
            let ((fa, _), (fb, target)) = (pair[0], pair[1]);
            let (Some(&ta), Some(&tb)) = (
                applied.get(&(life.actor, fa)),
                applied.get(&(life.actor, fb)),
            ) else {
                continue;
            };
            if tb <= ta + 1 || tb - ta > MAX_TICKS {
                continue;
            }
            let len = (tb - ta) as usize;
            let base = path.partition_point(|e| e.0 < ta);
            // Since `path` has strictly increasing sim ticks, checking endpoints guarantees full coverage of `ta..tb`.
            if base + len > path.len() || path[base].0 != ta || path[base + len - 1].0 != tb - 1 {
                continue;
            }
            // The path from the first update; past the tick the second was applied at, it goes on at its velocity.
            let current = (tb - ta) as i64;
            let (_, last_pos, last_vel) = path[base + len - 1];
            let position = |n: i64| -> Vec3A {
                if n < current {
                    path[base + n as usize].1
                } else {
                    last_pos + last_vel * ((n - current + 1) as f32 / 120.0)
                }
            };
            let mut errors: Vec<(i64, f32)> = OFFSETS
                .map(|d| current + d)
                .filter(|&n| n >= 1)
                .map(|n| (n, (position(n) - target).length()))
                .collect();
            errors.sort_by(|a, b| a.1.total_cmp(&b.1));
            let speed = path[base].2.length().min(last_vel.length());
            if speed >= MIN_SPEED
                && errors.len() >= 2
                && errors[1].1 >= RATIO * errors[0].1.max(1e-3)
            {
                bridges.insert((*life, fa, fb), errors[0].0);
            }
        }
    }
    let ball_bridges = bridge_ball_intervals(network, withheld);
    let bridged = infer_with_bridges(
        network,
        options.loadout_hitboxes,
        withheld,
        &bridges,
        &ball_bridges,
    );
    Ok(bridged)
}

fn ball_state_at(body: &NetworkBody, frame: usize) -> Option<BallState> {
    let at = |f: FrameIndex| f.get() == frame;
    let pos = body.position.as_ref().filter(|v| at(v.frame))?;
    let vel = body.linear_velocity.as_ref().filter(|v| at(v.frame))?;
    let mut state = BallState::default();
    state.phys.pos = Vec3A::from(pos.value);
    state.phys.vel = Vec3A::from(vel.value);
    if let Some(ang) = body.angular_velocity_raw.as_ref().filter(|v| at(v.frame)) {
        state.phys.ang_vel = Vec3A::from(ang.value) * 0.01;
    }
    if let Some(rot) = body.rotation.as_ref().filter(|v| at(v.frame))
        && let Some(q) = quaternion(rot.value)
    {
        state.phys.rot_mat = Mat3A::from_quat(q);
    }
    Some(state)
}

/// Exact integer tick intervals between consecutive ball updates that the smooth-motion chain breaks
/// (wall/floor/ceiling bounces, slow motion <= 300 UU/s, curved rolls, multi-frame gaps), recovered by
/// rolling a ball-only RocketSim arena.
fn bridge_ball_intervals(
    network: &NetworkReplay,
    withheld: Withheld,
) -> BTreeMap<(usize, usize), i64> {
    const MAX_SPAN_TICKS: i64 = 24;
    const MAX_POS_ERR: f32 = 0.5;
    const MAX_VEL_ERR: f32 = 5.0;
    const MIN_MARGIN: f32 = 2.0;

    let frames = &network.frames;
    let first_time = f64::from(frames.first().map_or(0.0, |f| f.time));
    let timeline = |f: usize| ((f64::from(frames[f].time) - first_time) * 120.0).round() as i64;
    let active = |f: usize| {
        frames[f]
            .game_state
            .as_ref()
            .is_some_and(|s| s.value == GameState::Active)
    };
    let packets: Vec<(usize, BallState)> = frames
        .iter()
        .filter_map(|frame| {
            let f = frame.index.get();
            let bs = frame.ball.as_ref().and_then(|b| ball_state_at(b, f))?;
            Some((f, bs))
        })
        .collect();
    let mut bcfg = ArenaConfig::new(GameMode::Soccar);
    bcfg.mem_weight_mode = ArenaMemWeightMode::Balanced;
    bcfg.mutators.boost_pads_enabled = false;
    let mut arena = Arena::new_with_config(bcfg);
    let mut out = BTreeMap::new();
    for pair in packets.windows(2) {
        let ((fa, ba), (fb, bb)) = (pair[0], pair[1]);
        if !(fa..=fb).all(|f| active(f) && !withheld.contains(f)) {
            continue;
        }
        let span = timeline(fb) - timeline(fa);
        if span <= 0 || span > MAX_SPAN_TICKS {
            continue;
        }
        // Skip pairs already cleanly chained by smooth linear motion in `update_ticks`.
        let (na, nb) = (ba.phys.vel.length(), bb.phys.vel.length());
        let smooth = span <= 12
            && na.min(nb) > 300.0
            && ba.phys.vel.dot(bb.phys.vel) >= 0.97 * na * nb
            && (na - nb).abs() <= 0.25 * na.max(nb);
        if smooth {
            let mean = 0.5 * (ba.phys.vel + bb.phys.vel);
            let spd2 = mean.length_squared();
            if spd2 > 1.0 {
                let dt = (bb.phys.pos - ba.phys.pos).dot(mean) / spd2 * 120.0;
                if dt.is_finite() && (dt - dt.round()).abs() <= 0.25 {
                    continue;
                }
            }
        }
        let d_lo = (timeline(fb.saturating_sub(1)) - timeline(fa)).max(1);
        let d_hi = (timeline(fb) - timeline(fa.saturating_sub(1))).min(40);
        if d_hi < d_lo {
            continue;
        }
        let max_step = (d_hi + 1).min(45);
        arena.set_ball_state(ba);
        let mut best: Option<(i64, f32, f32, f32)> = None;
        let mut second_cost = f32::INFINITY;
        for d in 1..=max_step {
            arena.step_tick();
            let s = arena.get_ball_state();
            let pe = (s.phys.pos - bb.phys.pos).length();
            let ve = (s.phys.vel - bb.phys.vel).length();
            let cost = pe + 0.2 * ve;
            if !cost.is_finite() {
                continue;
            }
            if d >= d_lo && d <= d_hi {
                match best {
                    None => best = Some((d, pe, ve, cost)),
                    Some(cur) if cost < cur.3 => {
                        second_cost = second_cost.min(cur.3);
                        best = Some((d, pe, ve, cost));
                    }
                    Some(_) => {
                        second_cost = second_cost.min(cost);
                    }
                }
            } else {
                second_cost = second_cost.min(cost);
            }
        }
        if let Some((d, pe, ve, cost)) = best
            && pe < MAX_POS_ERR
            && ve < MAX_VEL_ERR
            && (second_cost >= cost + MIN_MARGIN
                || (pe < 0.05
                    && ve < 0.5
                    && second_cost >= 0.5
                    && second_cost >= 10.0 * cost.max(1e-3)))
        {
            out.insert((fa, fb), d);
        }
    }
    out
}
