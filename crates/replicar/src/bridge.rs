//! Run bridging: car runs joined where a simulated path fixes the interval between two updates.

use std::collections::{BTreeMap, HashMap};

use glam::Vec3A;
use rocketsim::{Arena, ArenaConfig, ArenaMemWeightMode, GameMode};

use crate::decode::{ActorId, CarLife, GameState, NetworkReplay};
use crate::infer::{FittedInference, InferenceOptions};
use crate::restore::network_ball_state;
use crate::simulate::{SimulationOptions, simulate};
use crate::update_ticks::{UpdateTicks, Withheld, infer_with_bridges};
use crate::{Error, Meshes};

macro_rules! tblk { ($($t:tt)*) => { $($t)* }; }

/// `ticks` with the car and ball updates inferred again with the bridged intervals.
pub fn bridge_runs(
    network: &NetworkReplay,
    ticks: &UpdateTicks,
    meshes: &Meshes,
    inference: InferenceOptions,
    options: &SimulationOptions,
) -> Result<UpdateTicks, Error> {
    bridge_impl(network, ticks, meshes, inference, options)
}

tblk! {
fn bridge_impl(
    network: &NetworkReplay, ticks: &UpdateTicks, meshes: &Meshes,
    inference: InferenceOptions, options: &SimulationOptions,
) -> Result<UpdateTicks, Error> {
    let wh = Withheld(options.withheld.as_deref());
    let mut first = FittedInference::new(
        network, Some(ticks),
        InferenceOptions { air_schedules: false, input_fits: false, ..inference }, wh,
    );
    type PathMap = HashMap<ActorId, Vec<(u64, Vec3A, Vec3A)>>;
    let (mut paths, mut applied): (PathMap, HashMap<(ActorId, usize), u64>) = Default::default();
    simulate(network, Some(ticks), &mut first, meshes, options.clone(), |fr| {
        let now = fr.state.tick_count;
        for t in fr.applied_ticks.iter().filter(|t| t.car.is_some()) {
            applied.insert((t.car.unwrap(), fr.index.get()), now.saturating_sub(t.ticks));
        }
        for rec in &fr.ticks {
            for &(a, pl) in &fr.car_players {
                let Some(c) = rec.cars.get(pl.get()) else { continue };
                let (path, ent) =
                    (paths.entry(a).or_default(), (rec.sim_tick, c.phys.pos, c.phys.vel));
                if path.last().is_some_and(|l| l.0 == rec.sim_tick) {
                    *path.last_mut().unwrap() = ent;
                } else if path.last().is_none_or(|l| l.0 < rec.sim_tick) { path.push(ent); }
                else {
                    match path.binary_search_by_key(&rec.sim_tick, |e| e.0) {
                        Ok(i) => path[i] = ent,
                        Err(i) => path.insert(i, ent),
                    }
                }
            }
        }
    })?;
    let mut updates: BTreeMap<CarLife, Vec<(usize, Vec3A)>> = BTreeMap::new();
    for fr in &network.frames {
        for c in &fr.cars {
            if let Some(p) = c.body.position.as_ref().filter(|p| p.frame == fr.index) {
                updates.entry(c.life).or_default().push((fr.index.get(), Vec3A::from(p.value)));
            }
        }
    }
    let mut bridges = BTreeMap::new();
    for (life, list) in &updates {
        let Some(path) = paths.get(&life.actor) else { continue };
        for pair in list.windows(2) {
            let ((fa, _), (fb, tgt)) = (pair[0], pair[1]);
            let (Some(&ta), Some(&tb)) =
                (applied.get(&(life.actor, fa)), applied.get(&(life.actor, fb))) else { continue };
            if tb <= ta + 1 || tb - ta > 60 { continue; }
            let (len, base) = ((tb - ta) as usize, path.partition_point(|e| e.0 < ta));
            if base + len > path.len() || path[base].0 != ta || path[base + len - 1].0 != tb - 1 {
                continue;
            }
            let (cur, (_, lpos, lvel)) = ((tb - ta) as i64, path[base + len - 1]);
            let pos_at = |n: i64| if n < cur { path[base + n as usize].1 }
                else { lpos + lvel * ((n - cur + 1) as f32 / 120.0) };
            let mut errs: Vec<_> = (-3..=3).map(|d| cur + d).filter(|&n| n >= 1)
                .map(|n| (n, (pos_at(n) - tgt).length())).collect();
            errs.sort_by(|a, b| a.1.total_cmp(&b.1));
            if path[base].2.length().min(lvel.length()) >= 350.0
                && errs.len() >= 2 && errs[1].1 >= 3.0 * errs[0].1.max(1e-3)
            {
                bridges.insert((*life, fa, fb), errs[0].0);
            }
        }
    }
    Ok(infer_with_bridges(
        network, options.loadout_hitboxes, wh, &bridges, &bridge_ball_intervals(network, wh),
    ))
}
fn bridge_ball_intervals(
    network: &NetworkReplay, withheld: Withheld,
) -> BTreeMap<(usize, usize), i64> {
    let frs = &network.frames;
    let first_t = f64::from(frs.first().map_or(0.0, |f| f.time));
    let tl = |f: usize| ((f64::from(frs[f].time) - first_t) * 120.0).round() as i64;
    let act = |f: usize| frs[f].game_state.as_ref().is_some_and(|s| s.value == GameState::Active);
    let pkts: Vec<_> = frs.iter().filter_map(|fr| {
        Some((fr.index.get(), network_ball_state(fr.ball.as_ref()?, fr.index.get())?))
    }).collect();
    let mut bcfg = ArenaConfig::new(GameMode::Soccar);
    (bcfg.mem_weight_mode, bcfg.mutators.boost_pads_enabled) =
        (ArenaMemWeightMode::Balanced, false);
    let (mut arena, mut out) = (Arena::new_with_config(bcfg), BTreeMap::new());
    for pair in pkts.windows(2) {
        let ((fa, ba), (fb, bb)) = (pair[0], pair[1]);
        let span = tl(fb) - tl(fa);
        if !(fa..=fb).all(|f| act(f) && !withheld.contains(f)) || span <= 0 || span > 24 {
            continue;
        }
        let (na, nb) = (ba.phys.vel.length(), bb.phys.vel.length());
        if span <= 12 && na.min(nb) > 300.0 && ba.phys.vel.dot(bb.phys.vel) >= 0.97 * na * nb
            && (na - nb).abs() <= 0.25 * na.max(nb)
        {
            let m = 0.5 * (ba.phys.vel + bb.phys.vel);
            let s2 = m.length_squared();
            if s2 > 1.0 {
                let dt = (bb.phys.pos - ba.phys.pos).dot(m) / s2 * 120.0;
                if dt.is_finite() && (dt - dt.round()).abs() <= 0.25 { continue; }
            }
        }
        let (d_lo, d_hi) = (
            (tl(fb.saturating_sub(1)) - tl(fa)).max(1),
            (tl(fb) - tl(fa.saturating_sub(1))).min(40),
        );
        if d_hi < d_lo { continue; }
        arena.set_ball_state(ba);
        let (mut best, mut sec): (Option<(i64, f32, f32, f32)>, f32) = (None, f32::INFINITY);
        for d in 1..=(d_hi + 1).min(45) {
            arena.step_tick();
            let s = arena.get_ball_state();
            let (pe, ve) =
                ((s.phys.pos - bb.phys.pos).length(), (s.phys.vel - bb.phys.vel).length());
            let cost = pe + 0.2 * ve;
            if !cost.is_finite() { continue; }
            if d >= d_lo && d <= d_hi {
                match best {
                    None => best = Some((d, pe, ve, cost)),
                    Some(cur) if cost < cur.3 => {
                        (sec, best) = (sec.min(cur.3), Some((d, pe, ve, cost)));
                    }
                    Some(_) => sec = sec.min(cost),
                }
            } else { sec = sec.min(cost); }
        }
        if let Some((d, pe, ve, cost)) = best && pe < 0.5 && ve < 5.0
            && (sec >= cost + 2.0
                || (pe < 0.05 && ve < 0.5 && sec >= 0.5 && sec >= 10.0 * cost.max(1e-3)))
        {
            out.insert((fa, fb), d);
        }
    }
    out
}
}
